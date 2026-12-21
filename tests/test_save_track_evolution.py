import os
import sys
import warnings

import h5py
import numpy as np
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "misc"))
from get_evolution_HBT_tracks import save_evolution


@pytest.mark.skipif(not h5py.get_config().mpi, reason="requires parallel h5py")
def test_output_dimensions(tmp_path):
    """
    Check the output datasets have the subhalo as the first dimension and the
    snapshot as the second, for both scalar and vector properties
    """
    n_snap, n_track = 4, 5
    mass = np.arange(n_snap * n_track).reshape(n_snap, n_track)
    position = np.arange(n_snap * n_track * 3).reshape(n_snap, n_track, 3)
    # The values are stored as a list with an entry for each snapshot
    evolution = {
        "BoundSubhalo/TotalMass": [[arr] for arr in mass],
        "BoundSubhalo/CentreOfMass": [[arr] for arr in position],
    }
    filename = str(tmp_path / "evolution.hdf5")
    save_evolution(np.zeros(n_snap), evolution, filename)

    with h5py.File(filename, "r") as file:
        mass_evolution = file["BoundSubhalo/TotalMass"][:]
        assert mass_evolution.shape == (n_track, n_snap)
        assert np.array_equal(mass_evolution[2], mass[:, 2])
        position_evolution = file["BoundSubhalo/CentreOfMass"][:]
        assert position_evolution.shape == (n_track, n_snap, 3)
        assert np.array_equal(position_evolution[2], position[:, 2])
