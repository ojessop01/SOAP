"""Regression tests for SOAP/core/ pipeline bug fixes."""

import inspect
import h5py
from mpi4py import MPI
import numpy as np
import unyt

from SOAP.core import combine_chunks, domain_decomposition, result_set, shared_array
from SOAP.core.category_filter import CategoryFilter
from SOAP.core.parameter_file import ParameterFile
from SOAP.core.snapshot_datasets import SnapshotDatasets


def test_spatial_sort_non_cubic_cell_grid():
    # B3: non-cubic cell grid (4, 3, 2) must use C-order stride i*(d1*d2) + j*d2 + k
    comm = MPI.COMM_WORLD
    cellgrid = type(
        "CG",
        (),
        {
            "cell_size": unyt.unyt_array([1.0, 1.0, 1.0], units="Mpc"),
            "dimension": np.array([4, 3, 2], dtype=np.int64),
            "nr_cells": np.array([24], dtype=np.int64),
        },
    )()
    # Halos at cells (3, 2, 1) -> linear index 23, and (1, 0, 1) -> linear index 7
    cofp = unyt.unyt_array([[3.5, 2.5, 1.5], [1.5, 0.5, 1.5]], units="Mpc")
    idx = np.array([10, 20], dtype=np.int64)
    order, counts = combine_chunks.spatial_sort(cofp, idx, cellgrid, comm)
    assert counts.shape == (24,)
    assert counts[7] == 1 and counts[23] == 1
    np.testing.assert_array_equal(order, [1, 0])


def test_snapshot_datasets_scans_past_file_zero_and_isolates_named_columns(tmp_path):
    # B26 & B27: PartType4 absent from file 0 must still be discovered in file 1,
    # and extra-input NamedColumns for PartType4 must not overwrite PartType0.
    snap0 = tmp_path / "snap.0.hdf5"
    snap1 = tmp_path / "snap.1.hdf5"
    extra0 = tmp_path / "extra.0.hdf5"
    extra1 = tmp_path / "extra.1.hdf5"

    with h5py.File(snap0, "w") as f:
        h = f.create_group("Header")
        h.attrs["NumFilesPerSnapshot"] = np.array([2])
        h.attrs["NumPart_Total"] = np.array([2, 0, 0, 0, 2, 0, 0])
        h.attrs["NumPart_Total_HighWord"] = np.zeros(7, dtype=np.int64)
        g0 = f.create_group("PartType0")
        g0.create_dataset("SpeciesFractions", data=np.zeros((2, 2)))
        nc = f.create_group("SubgridScheme/NamedColumns")
        nc.create_dataset("SpeciesFractions", data=np.array([b"HI", b"H2"]))

    with h5py.File(snap1, "w") as f:
        h = f.create_group("Header")
        h.attrs["NumFilesPerSnapshot"] = np.array([2])
        h.attrs["NumPart_Total"] = np.array([2, 0, 0, 0, 2, 0, 0])
        h.attrs["NumPart_Total_HighWord"] = np.zeros(7, dtype=np.int64)
        g4 = f.create_group("PartType4")
        g4.create_dataset("Masses", data=np.ones(2))

    with h5py.File(extra0, "w") as f:
        h = f.create_group("Header")
        h.attrs["NumFilesPerSnapshot"] = np.array([2])
        h.attrs["NumPart_Total"] = np.array([0, 0, 0, 0, 2, 0, 0])
        h.attrs["NumPart_Total_HighWord"] = np.zeros(7, dtype=np.int64)
        g4 = f.create_group("PartType4")
        g4.create_dataset("SpeciesFractions", data=np.zeros((2, 1)))
        nc = f.create_group("SubgridScheme/NamedColumns")
        nc.create_dataset("SpeciesFractions", data=np.array([b"Other"]))

    with h5py.File(extra1, "w") as f:
        h = f.create_group("Header")
        h.attrs["NumFilesPerSnapshot"] = np.array([2])
        h.attrs["NumPart_Total"] = np.array([0, 0, 0, 0, 2, 0, 0])
        h.attrs["NumPart_Total_HighWord"] = np.zeros(7, dtype=np.int64)

    sd = SnapshotDatasets(
        [str(tmp_path / "snap.{file_nr}.hdf5"), str(tmp_path / "extra.{file_nr}.hdf5")]
    )
    assert "Masses" in sd.datasets_in_file.get("PartType4", set())
    assert sd.get_column_index("PartType0/SpeciesFractions", "HI") == 0
    assert sd.get_column_index("PartType4/SpeciesFractions", "Other") == 0


def test_peano_decomposition_all_large_halos_no_zerodiv():
    # B28: when all halos exceed separate_chunks threshold, total_nr_small_halos == 0
    # and nr_chunks == 0 previously raised ZeroDivisionError.
    comm = MPI.COMM_WORLD
    box = 100.0 * unyt.Mpc
    local_halo = {
        "index": np.array([0, 1], dtype=np.int64),
        "cofp": unyt.unyt_array([[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]], units="Mpc"),
        "nr_bound_part": np.array([10000, 20000], dtype=np.int64),
    }
    separate = [{"n_bound_threshold": 5000, "n_halo_per_chunk": 1}]
    chunks = domain_decomposition.peano_decomposition(
        box, local_halo, nr_chunks=4, comm=comm, separate_chunks=separate
    )
    assert np.sum(chunks) == 2


def test_compute_descendant_index_uint64_track_id_stays_integer():
    # B31: np.where(survived, uint64_track_id, int64_desc_id) previously promoted to float64,
    # losing precision for TrackIds above 2**53 (and mismatching in parallel_match).
    comm = MPI.COMM_WORLD
    tid_even = np.int64(2**53)
    tid0 = np.uint64(2**53 + 1)
    tid1 = np.uint64(2**53 + 3)
    track_id = np.array([tid0, tid1], dtype=np.uint64)
    next_data = {
        "TrackId": np.array([tid0, tid1], dtype=np.int64),
        "SinkTrackId": np.array([-1, -1], dtype=np.int64),
        "DescendantTrackId": np.array([-1, np.int64(tid0)], dtype=np.int64),
        "nr_bound_part": np.array([100, 0], dtype=np.int64),
    }
    # Include 2**53 before 2**53 + 1: float64 rounds 2**53 + 1 down to 2**53
    next_track_id = np.array([tid_even, np.int64(tid0)], dtype=np.int64)
    desc_idx, desc_type = combine_chunks.compute_descendant_index(
        track_id, next_data, next_track_id, comm
    )
    np.testing.assert_array_equal(desc_idx, [1, 1])
    np.testing.assert_array_equal(desc_type, [0, 1])


def test_category_filter_get_do_calculation_does_not_mutate_default_dict():
    # B46: calling get_do_calculation with dmo=True must not pollute the default {}
    # for subsequent dmo=False calls.
    filters = {
        "general": {"limit": 100, "properties": ["BoundSubhalo/NumberOfGasParticles"]},
        "gas": {"limit": 10, "properties": ["BoundSubhalo/NumberOfGasParticles"]},
        "dm": {"limit": 10, "properties": ["BoundSubhalo/NumberOfDarkMatterParticles"]},
        "star": {"limit": 10, "properties": ["BoundSubhalo/NumberOfStarParticles"]},
        "baryon": {"limit": 10, "properties": ["BoundSubhalo/NumberOfGasParticles"]},
    }
    cf_dmo = CategoryFilter(filters, dmo=True)
    cf_dmo.get_do_calculation(
        {
            "BoundSubhalo/NumberOfDarkMatterParticles": (
                unyt.unyt_array(500, units="dimensionless"),
                "",
                True,
                0,
            ),
        }
    )

    cf_hydro = CategoryFilter(filters, dmo=False)
    res = cf_hydro.get_do_calculation(
        {
            "BoundSubhalo/NumberOfGasParticles": (
                unyt.unyt_array(500, units="dimensionless"),
                "",
                True,
                0,
            ),
            "BoundSubhalo/NumberOfDarkMatterParticles": (
                unyt.unyt_array(500, units="dimensionless"),
                "",
                True,
                0,
            ),
            "BoundSubhalo/NumberOfStarParticles": (
                unyt.unyt_array(500, units="dimensionless"),
                "",
                True,
                0,
            ),
        }
    )
    assert bool(res["gas"]) is True


def test_result_set_concatenate_preserves_metadata_and_checks_all_sets():
    # B47: result_set.concatenate previously dropped physical/a_exponent metadata
    # and skipped validating middle ResultSets.
    rs1 = result_set.ResultSet(1)
    rs2 = result_set.ResultSet(1)
    rs1.append({"A": (unyt.unyt_array(1.0, units="Msun"), "desc", True, 0)})
    rs2.append({"A": (unyt.unyt_array(2.0, units="Msun"), "desc", True, 0)})
    out = result_set.concatenate([rs1, rs2])
    assert len(out.result_arrays["A"]) == 4
    assert out.result_arrays["A"][2] is True
    assert out.result_arrays["A"][3] == 0


def test_get_metadata_from_chunk_file_preserves_3d_shape(tmp_path):
    # B32: shape (N, 3, 3) was previously truncated to (3,) instead of (3, 3)
    reg = unyt.UnitRegistry()
    reg.add("a", 1.0, unyt.dimensions.dimensionless)
    reg.add("h", 1.0, unyt.dimensions.dimensionless)
    reg.add("snap_length", 1.0, unyt.dimensions.length)
    reg.add("snap_mass", 1.0, unyt.dimensions.mass)
    reg.add("snap_time", 1.0, unyt.dimensions.time)
    reg.add("snap_current", 1.0, unyt.dimensions.current_mks)
    reg.add("snap_temperature", 1.0, unyt.dimensions.temperature)
    fn = tmp_path / "chunk.hdf5"
    with h5py.File(fn, "w") as f:
        f.create_group("InputHalos")
        g = f.create_group("BoundSubhalo")
        d = g.create_dataset("Mat", data=np.zeros((2, 3, 3), dtype=np.float32))
        d.attrs["Description"] = "matrix"
        d.attrs["Conversion factor to CGS (not including cosmological corrections)"] = [
            1.0
        ]
        d.attrs["U_L exponent"] = [0.0]
        d.attrs["U_M exponent"] = [0.0]
        d.attrs["U_t exponent"] = [0.0]
        d.attrs["U_I exponent"] = [0.0]
        d.attrs["U_T exponent"] = [0.0]
        d.attrs["Value stored as physical"] = [1]
        d.attrs["Property can be converted to comoving"] = [1]
        d.attrs["a-scale exponent"] = [0.0]
        d.attrs["h-scale exponent"] = [0.0]

    hp = type("HP", (), {"group_name": "BoundSubhalo"})()
    meta = result_set.get_metadata_from_chunk_file(str(fn), [hp], reg)
    assert meta[0][1] == (3, 3)


def test_shared_array_queries_mpi_proc_null():
    # B49: SharedArray must call Shared_query(MPI.PROC_NULL), not Shared_query(0)
    src = inspect.getsource(shared_array.SharedArray.__init__)
    assert "Shared_query(MPI.PROC_NULL)" in src


def test_parameter_file_renclose_enabled_handles_snipshot_dict():
    # B55: renclose_enabled() previously returned the raw dict (always truthy)
    pf = object.__new__(ParameterFile)
    pf.parameters = {
        "SubhaloProperties": {
            "properties": {"EncloseRadius": {"snapshot": True, "snipshot": False}}
        }
    }
    pf.property_filters = {"SubhaloProperties": {"EncloseRadius": False}}
    assert pf.renclose_enabled() is False
