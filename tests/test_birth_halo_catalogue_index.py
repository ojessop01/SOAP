import os
import subprocess
import sys

import h5py
import numpy as np

MISC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "misc")


def write_snapshots(directory):
    """
    Write two snapshots, where the first one does not have any stars
    """
    star_ids = [None, [4, 2]]
    group_nr = [None, [8, 7]]
    for snap_nr in range(2):
        with h5py.File(f"{directory}/snap_{snap_nr:04d}.0.hdf5", "w") as file:
            file.create_group("Header").attrs["NumFilesPerSnapshot"] = [1]
            file["PartType1/ParticleIDs"] = [1]
            if star_ids[snap_nr] is not None:
                file["PartType4/ParticleIDs"] = star_ids[snap_nr]
        with h5py.File(f"{directory}/membership_{snap_nr:04d}.0.hdf5", "w") as file:
            file["PartType1/GroupNr_bound"] = [0]
            if star_ids[snap_nr] is not None:
                file["PartType4/GroupNr_bound"] = group_nr[snap_nr]


def test_snapshot_without_stars(tmp_path):
    """
    Older versions of SWIFT don't write any star datasets if there are no stars
    """
    write_snapshots(tmp_path)
    subprocess.run(
        [sys.executable, f"{MISC_DIR}/compute_BirthHaloCatalogueIndex.py"]
        + [f"--snap-basename={tmp_path}/snap_{{snap_nr:04d}}"]
        + [f"--membership-basename={tmp_path}/membership_{{snap_nr:04d}}"]
        + [f"--output-basename={tmp_path}/birth_{{snap_nr:04d}}"]
        + ["--final-snap-nr=1"],
        check=True,
    )
    with h5py.File(tmp_path / "birth_0001.0.hdf5", "r") as file:
        assert np.array_equal(file["PartType4/BirthHaloCatalogueIndex"], [8, 7])
        assert np.array_equal(file["PartType4/FirstSnapshot"], [1, 1])
