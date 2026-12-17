"""Regression tests for misc/ script bug fixes."""

import importlib.util
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pytest
import unyt

import SOAP

MISC_DIR = Path(SOAP.__file__).resolve().parent.parent / "misc"


def _load_misc_module(name):
    path = MISC_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"soap_misc_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_load_symmetric_matrix_empty_input():
    # B56: build_matrix previously indexed flattened_matrix[0], raising IndexError on (0, 6).
    from swiftsimio.objects import cosmo_array

    mod = _load_misc_module("load_symmetric_matrix")
    arr = cosmo_array(
        np.zeros((0, 6), dtype=np.float64),
        units="Mpc**2",
        comoving=False,
        scale_factor=1.0,
        scale_exponent=0,
    )
    out = mod.build_matrix(arr)
    assert out.shape == (0, 3, 3)


def test_xray_calculator_interpolate_metals_axis_shape():
    # X_Ray has shape (n_z, n_He, n_metals, n_T, n_nH); previously allocated
    # (N_part, X_Ray.shape[1]) instead of (N_part, X_Ray.shape[2]).
    mod = _load_misc_module("xray_calculator")
    # Choose n_He=2 != n_metals=4 so the old code raises a broadcasting ValueError
    X_Ray = np.zeros((2, 2, 4, 2, 2), dtype=np.float32)
    z = np.zeros(3, dtype=np.int64)
    w = np.full(3, 0.5, dtype=np.float32)
    abund = np.ones((3, 3), dtype=np.float32)
    out = mod.XrayCalculator.get_table_interp(
        z, z, z, w, w, w, w, w, w, w, w, X_Ray, abund
    )
    assert out.shape == (3,)
    assert np.all(np.isfinite(out))


def test_xray_calculator_fill_value_and_mixed_observing_types():
    # Out-of-range particles must get fill_value in luminosities, and mixed
    # observing_types (energies + photon) must raise ValueError.
    mod = _load_misc_module("xray_calculator")
    calc = object.__new__(mod.XrayCalculator)
    tbl = np.zeros((2, 2, 4, 2, 2), dtype=np.float32)
    calc.tables = {
        "band0": {
            "energies_intrinsic": tbl,
            "photon_intrinsic": tbl,
        }
    }

    z = np.zeros(1, dtype=np.int64)
    w = np.full(1, 0.5, dtype=np.float32)
    abund = np.ones((1, 5), dtype=np.float32)
    joint_mask = np.array([False, True])
    volumes = np.array([1.0, 1.0])
    data_n = np.array([-2.0, -2.0])

    lum = calc.interpolate_X_Ray(
        z,
        z,
        z,
        w,
        w,
        w,
        w,
        w,
        w,
        w,
        w,
        abund,
        joint_mask,
        volumes,
        data_n,
        bands=["band0"],
        observing_types=["energies_intrinsic"],
        fill_value=-99.0,
    )
    assert lum[0, 0].value == pytest.approx(-99.0)

    with pytest.raises(ValueError, match="unit family"):
        calc.interpolate_X_Ray(
            z,
            z,
            z,
            w,
            w,
            w,
            w,
            w,
            w,
            w,
            w,
            abund,
            joint_mask,
            volumes,
            data_n,
            bands=["band0", "band0"],
            observing_types=["energies_intrinsic", "photon_intrinsic"],
            fill_value=0.0,
        )


def test_compare_new_implementation_2d_mismatch_percentage(tmp_path, capsys):
    # Previously divided by len(arr) instead of arr.size, reporting >100% for 2D arrays.
    mod = _load_misc_module("compare_new_implementation")
    f1 = tmp_path / "old.hdf5"
    f2 = tmp_path / "new.hdf5"
    with h5py.File(f1, "w") as a, h5py.File(f2, "w") as b:
        a.create_dataset("vec", data=np.zeros((2, 3), dtype=np.float32))
        b.create_dataset("vec", data=np.ones((2, 3), dtype=np.float32))

    with h5py.File(f1, "r") as a, h5py.File(f2, "r") as b:
        mod.test_dataset_values(a, b)

    out = capsys.readouterr().out
    assert "100.00000%" in out


def test_calculate_fof_radii_help_succeeds():
    # --reset-ids previously passed a tuple for help=..., crashing argparse on --help.
    res = subprocess.run(
        [sys.executable, str(MISC_DIR / "calculate_fof_radii.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_get_evolution_hbt_tracks_unmatched_and_vector_axes(tmp_path, monkeypatch):
    # B10: unmatched TrackIds (order == -1) previously failed/wrapped in fetch_elements,
    # TrackId missing from properties crashed, and .T scrambled vector axes.
    mod = _load_misc_module("get_evolution_HBT_tracks")
    orig_file = h5py.File

    def _serial_file(name, mode="r", **kwargs):
        kwargs.pop("driver", None)
        kwargs.pop("comm", None)
        return orig_file(name, mode, **kwargs)

    monkeypatch.setattr(mod.h5py, "File", _serial_file)
    monkeypatch.setattr(
        mod.phdf5,
        "collective_write",
        lambda group, name, data, comm: group.create_dataset(name, data=data),
    )
    snap_fn = tmp_path / "halo_properties_0000.hdf5"
    out_fn = tmp_path / "tracks_out.hdf5"
    with h5py.File(snap_fn, "w") as f:
        h = f.create_group("Header")
        h.attrs["Redshift"] = np.array([0.0])
        h.attrs["NumFilesPerSnapshot"] = np.array([1])
        f.create_group("InputHalos/HBTplus").create_dataset(
            "TrackId", data=np.array([10, 20], dtype=np.int64)
        )
        f.create_group("BoundSubhalo").create_dataset(
            "CentreOfMass",
            data=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64),
        )

    redshifts, prop_evol = mod.get_SOAP_property_evolution(
        [str(snap_fn)],
        np.array([10, 999], dtype=np.int64),
        ["BoundSubhalo/CentreOfMass"],
    )
    mod.save_evolution(redshifts, prop_evol, str(out_fn))

    with h5py.File(out_fn, "r") as f:
        com = f["BoundSubhalo/CentreOfMass"][:]
        assert com.shape == (2, 1, 3)
        np.testing.assert_allclose(com[0, 0], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(com[1, 0], [0.0, 0.0, 0.0])


def test_reorder_swift_fof_clears_create_file_flag():
    # B7: create_file was never set to False, overwriting earlier particle types.
    src = (MISC_DIR / "reorder_swift_fof.py").read_text()
    assert "create_file = False" in src


def test_hdecompose_hydrogen_fractions_h2_multiplies_neutral_frac():
    # B9: H2 fraction previously omitted `* neutral_frac`.
    src = (MISC_DIR / "hdecompose_hydrogen_fractions.py").read_text()
    assert "molecular_mass_frac * neutral_frac / 2" in src


def test_convert_eagle_skips_integer_conversion_factor():
    # B8: arr *= conversion_factor previously raised UFuncTypeError on integer arrays.
    src = (MISC_DIR / "convert_eagle.py").read_text()
    assert "not np.issubdtype(arr.dtype, np.integer)" in src
