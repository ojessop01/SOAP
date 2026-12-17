"""Regression tests for SOAP/catalogue_readers/ fixes."""

import inspect
import h5py
import numpy as np
import unyt

from SOAP.catalogue_readers import (
    read_hbtplus,
    read_rockstar,
    read_subfind,
    read_vr,
)


class _DummyComm:
    """Minimal MPI communicator stub for unit tests."""

    def __init__(self, rank=0, size=1, bcast_values=None):
        self._rank = rank
        self._size = size
        self._bcast_iter = iter(bcast_values) if bcast_values is not None else None

    def Get_rank(self):
        return self._rank

    def Get_size(self):
        return self._size

    def bcast(self, x, root=0):
        if self._bcast_iter is not None:
            return next(self._bcast_iter)
        return x

    def allreduce(self, x, op=None):
        return x

    def allgather(self, x):
        return [x]

    def scan(self, x):
        return x


def _make_registry(a=0.5):
    reg = unyt.UnitRegistry()
    reg.add("swift_mpc", 1.0, unyt.dimensions.length, tex_repr="Mpc")
    reg.add("swift_msun", 1.0, unyt.dimensions.mass, tex_repr="M_\\odot")
    reg.add("a", a, unyt.dimensions.dimensionless)
    return reg


def _write_rockstar_parents(path, rows):
    """Write a minimal Rockstar parents_*.list file with 46 columns."""
    with open(path, "w") as f:
        for row in rows:
            cols = ["0"] * 46
            cols[0] = str(row["ID"])
            cols[1] = str(row["DescID"])
            cols[5] = str(row["Rvir"])
            cols[7] = str(row["Np"])
            cols[8] = str(row["X"])
            cols[9] = str(row["Y"])
            cols[10] = str(row["Z"])
            cols[45] = str(row["PID"])
            f.write(" ".join(cols) + "\n")


def test_rockstar_group_file_single_halo_and_int64_ids(tmp_path):
    # B34 & B56: 1-halo parents file must stay 1D and use int64 for ID/DescID/PID
    big_id = 2**33 + 7
    pfile = tmp_path / "parents_0.list"
    _write_rockstar_parents(
        pfile,
        [
            {
                "ID": big_id,
                "DescID": big_id + 1,
                "Rvir": 120.0,
                "Np": 50,
                "X": 1.0,
                "Y": 2.0,
                "Z": 3.0,
                "PID": -1,
            }
        ],
    )
    data = read_rockstar.read_group_file(str(pfile))
    assert data.ndim == 1
    assert data["ID"].dtype == np.int64
    assert data["DescID"].dtype == np.int64
    assert data["PID"].dtype == np.int64
    assert int(data["ID"][0]) == big_id


def test_rockstar_catalogue_column_stack_and_empty_rank_dtype(tmp_path, monkeypatch):
    # B6 & B34: read_rockstar_catalogue must build (N, 3) cofp and use float64 on all ranks
    snap_dir = tmp_path / "snapshot_0000"
    tree_dir = tmp_path / "merger_tree" / "snapshot_0000"
    snap_dir.mkdir()
    tree_dir.mkdir(parents=True)
    base = snap_dir / "halos_0000"
    _write_rockstar_parents(
        tree_dir / "parents_0000.list",
        [
            {
                "ID": 10,
                "DescID": 11,
                "Rvir": 200.0,
                "Np": 100,
                "X": 1.0,
                "Y": 2.0,
                "Z": 3.0,
                "PID": -1,
            },
            {
                "ID": 20,
                "DescID": 21,
                "Rvir": 150.0,
                "Np": 80,
                "X": 4.0,
                "Y": 5.0,
                "Z": 6.0,
                "PID": 10,
            },
        ],
    )
    (snap_dir / "halos_0000.0.bin").write_bytes(b"")

    class _FakeHalosFile:
        def __init__(self, path, **kwargs):
            self._data = {"Header": type("H", (), {"attrs": {"h0": np.float32(0.7)}})()}

        def __getitem__(self, k):
            return self._data[k]

    monkeypatch.setattr(read_rockstar, "HalosFile", _FakeHalosFile)
    monkeypatch.setattr(
        read_rockstar,
        "locate_files",
        lambda b: (
            str(snap_dir / "halos_0000.%(file_nr)d.bin"),
            str(tree_dir / "parents_0000.list"),
            1,
            1,
        ),
    )
    reg = _make_registry(a=0.5)
    a_unit = unyt.Unit("a", registry=reg)
    box = unyt.unyt_quantity(100.0, units="swift_mpc", registry=reg)

    # Rank 0 reads the file
    res_r0 = read_rockstar.read_rockstar_catalogue(
        _DummyComm(rank=0, size=2), str(base), a_unit, reg, box
    )
    assert res_r0["cofp"].shape == (2, 3)
    assert res_r0["cofp"].dtype == np.float64
    assert res_r0["search_radius"].dtype == np.float64

    # Rank 1 reads 0 files — must match rank 0 dtype
    res_r1 = read_rockstar.read_rockstar_catalogue(
        _DummyComm(
            rank=1,
            size=2,
            bcast_values=[
                (
                    str(snap_dir / "halos_0000.%(file_nr)d.bin"),
                    str(tree_dir / "parents_0000.list"),
                    1,
                ),
                np.float32(0.7),
            ],
        ),
        str(base),
        a_unit,
        reg,
        box,
    )
    assert res_r1["cofp"].dtype == res_r0["cofp"].dtype
    assert res_r1["search_radius"].dtype == res_r0["search_radius"].dtype


def test_vr_comoving_length_divides_by_h(tmp_path, monkeypatch):
    # B5: comoving 1/h lengths must be divided by h, not multiplied by h
    base = tmp_path / "vr"
    prop_file = tmp_path / "vr.properties"
    with h5py.File(prop_file, "w") as f:
        f.create_dataset("Num_of_files", data=np.array([1]))
        u = f.create_group("UnitInfo")
        u.attrs["Comoving_or_Physical"] = 1
        u.attrs["Length_unit_to_kpc"] = 1000.0  # Mpc/h
        s = f.create_group("SimulationInfo")
        s.attrs["h_val"] = 0.7

    class _FakeMultiFile:
        def __init__(self, fmt, file_nr_dataset=None, comm=None):
            self.fmt = fmt

        def read(self, datasets):
            if "properties" in self.fmt:
                return {
                    "ID": np.array([1], dtype=np.int64),
                    "Structuretype": np.array([10], dtype=np.int32),
                    "hostHaloID": np.array([-1], dtype=np.int64),
                    "numSubStruct": np.array([0], dtype=np.int64),
                    "Xc": np.array([7.0]),
                    "Yc": np.array([14.0]),
                    "Zc": np.array([21.0]),
                    "Xcmbp": np.array([7.0]),
                    "Ycmbp": np.array([14.0]),
                    "Zcmbp": np.array([21.0]),
                    "R_size": np.array([0.7]),
                }
            return {"Parent_halo_ID": np.array([-1], dtype=np.int64)}

    monkeypatch.setattr(read_vr.phdf5, "MultiFile", _FakeMultiFile)
    monkeypatch.setattr(
        read_vr,
        "read_vr_group_sizes",
        lambda basename, suffix, comm: (
            np.array([50], dtype=np.int64),
            np.array([0], dtype=np.int64),
        ),
    )
    reg = _make_registry(a=1.0)
    a_unit = unyt.Unit("a", registry=reg)
    box = unyt.unyt_quantity(100.0, units="swift_mpc", registry=reg)

    res = read_vr.read_vr_catalogue(_DummyComm(), str(base), a_unit, reg, box)
    # 7.0 Mpc/h / 0.7 = 10.0 Mpc (master gave 7.0 * 0.7 = 4.9 Mpc); search_radius = 1.01 * R_size
    np.testing.assert_allclose(res["cofp"].value[0], [10.0, 20.0, 30.0], rtol=1e-6)
    np.testing.assert_allclose(res["search_radius"].value[0], 1.01, rtol=1e-6)


def test_vr_single_file_datasets_without_dot_zero(tmp_path, monkeypatch):
    # B51: read_vr_datasets must handle single-file VR outputs without .0 suffix
    base = tmp_path / "vr_single"
    (tmp_path / "vr_single.catalog_particles").write_bytes(b"")
    seen_fmt = {}

    class _CaptureMultiFile:
        def __init__(self, fmt, file_nr_dataset=None, comm=None):
            seen_fmt["fmt"] = fmt

        def read(self, datasets, return_file_nr=None):
            return {}

    monkeypatch.setattr(read_vr.phdf5, "MultiFile", _CaptureMultiFile)
    read_vr.read_vr_datasets(str(base), "catalog_particles", ["Particle_IDs"])
    assert seen_fmt["fmt"] == str(tmp_path / "vr_single.catalog_particles")


def test_hbtplus_groupnr_parameters_log_fallback(tmp_path, monkeypatch):
    # B50: read_hbtplus_groupnr falls back to Parameters.log when HDF5 Units group is absent
    snap_dir = tmp_path / "000"
    snap_dir.mkdir()
    (tmp_path / "Parameters.log").write_text("VelInKmS 123.45\n")
    hbt_file = snap_dir / "SubSnap_000.0.hdf5"
    with h5py.File(hbt_file, "w") as f:
        f.create_dataset("NumberOfFiles", data=np.array([1], dtype=np.int32))
        dt = np.dtype([("TrackId", np.int64), ("Nbound", np.int64)])
        f.create_dataset("Subhalos", data=np.zeros(0, dtype=dt))
        f.create_dataset(
            "SubhaloParticles", data=np.empty(0, dtype=h5py.vlen_dtype(np.int64))
        )
        f.create_dataset(
            "PotentialEnergies", data=np.empty(0, dtype=h5py.vlen_dtype(np.float32))
        )

    res = read_hbtplus.read_hbtplus_groupnr(
        str(snap_dir / "SubSnap_000"),
        read_potential_energies=True,
        registry=_make_registry(a=1.0),
    )
    assert res[0] == 0 and res[-1] is not None


def test_vr_and_subfind_pass_comm_to_multifile():
    # B57: phdf5.MultiFile calls in read_vr_catalogue, read_vr_group_sizes, and
    # read_gadget4_catalogue must forward comm=comm
    for fn in (
        read_vr.read_vr_catalogue,
        read_vr.read_vr_group_sizes,
        read_subfind.read_gadget4_catalogue,
    ):
        src = inspect.getsource(fn)
        assert "comm=comm" in src
