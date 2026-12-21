import warnings

import h5py
import numpy as np
import pytest
import unyt

from SOAP.catalogue_readers.read_hbtplus import read_hbtplus_groupnr


@pytest.mark.parametrize("units_in_file", [True, False])
def test_potential_energy_units(tmp_path, units_in_file):
    """
    Older versions of HBTplus don't write a Units group to the catalogues, in
    which case the units have to be read from the Parameters.log file.
    """
    snap_dir = tmp_path / "000"
    snap_dir.mkdir()
    basename = str(snap_dir / "SubSnap_000")
    ids = [np.array([4, 2, 7]), np.array([1, 3])]
    energies = [np.array([-3.0, -2.0, -1.0]), np.array([-5.0, -4.0])]
    with h5py.File(f"{basename}.0.hdf5", "w") as file:
        file["NumberOfFiles"] = [1]
        file["Subhalos"] = np.array(
            [(0, 3), (1, 2)], dtype=[("TrackId", np.int64), ("Nbound", np.int64)]
        )
        for name, arrays, dtype in [
            ("SubhaloParticles", ids, np.int64),
            ("PotentialEnergies", energies, np.float32),
        ]:
            dset = file.create_dataset(name, (2,), dtype=h5py.vlen_dtype(dtype))
            for i, arr in enumerate(arrays):
                dset[i] = arr
        if units_in_file:
            file["Units/VelInKmS"] = [10.0]
    if not units_in_file:
        with open(tmp_path / "Parameters.log", "w") as file:
            file.write("#VER 1.16.1\nMassInMsunh 1e10\nLengthInMpch 1\nVelInKmS 10\n")

    # Catch deprecation warning from VirgoDC
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        nr_halos, ids_bound, grnr_bound, _, potential_energies = read_hbtplus_groupnr(
            basename, read_potential_energies=True, registry=unyt.UnitRegistry()
        )

    assert nr_halos == 2
    assert np.array_equal(ids_bound, np.concatenate(ids))
    assert np.array_equal(grnr_bound, [0, 0, 0, 1, 1])
    np.testing.assert_allclose(
        potential_energies.to_value("km**2/s**2"), 100 * np.concatenate(energies)
    )
