import warnings

import h5py
import numpy as np
import pytest

from SOAP.catalogue_readers.read_vr import read_vr_groupnr


@pytest.mark.parametrize("suffix", ["", ".0"])
def test_read_vr_groupnr(tmp_path, suffix):
    """
    Read the group membership from a VR output which consists of a single
    file. VR adds a file number to the filenames if it was run with MPI.
    """
    basename = str(tmp_path / "vr_0000")
    with h5py.File(f"{basename}.catalog_groups{suffix}", "w") as file:
        file["Num_of_files"] = [1]
        file["Offset"] = [0, 3]
        file["Offset_unbound"] = [0, 1]
    with h5py.File(f"{basename}.catalog_particles{suffix}", "w") as file:
        file["Num_of_files"] = [1]
        file["Particle_IDs"] = [5, 3, 8, 1, 9]
    with h5py.File(f"{basename}.catalog_particles.unbound{suffix}", "w") as file:
        file["Num_of_files"] = [1]
        file["Particle_IDs"] = [2, 4]

    # Catch deprecation warning from VirgoDC
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        nr_halos, ids_bound, grnr_bound, rank_bound = read_vr_groupnr(basename)

    assert nr_halos == 2
    assert np.array_equal(ids_bound, [5, 3, 8, 1, 9])
    assert np.array_equal(grnr_bound, [0, 0, 0, 1, 1])
    assert np.array_equal(rank_bound, [0, 1, 2, 0, 1])
