import os
import subprocess
import sys

import h5py
import numpy as np
import pytest

MISC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "misc")


def write_snapshots(directory):
    """
    Write two snapshots, with a star forming between them
    """
    star_ids = [[2], [4, 2]]
    group_nr = [[5], [8, 7]]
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


def run_script(directory, script, *args, **kwargs):
    return subprocess.run(
        [sys.executable, f"{MISC_DIR}/{script}", *args], cwd=directory, **kwargs
    )


def test_birth_index_scripts(tmp_path):
    """
    Check we can run the scripts using filenames which don't have a directory
    """
    write_snapshots(tmp_path)
    run_script(
        tmp_path,
        "compute_BirthHaloCatalogueIndex.py",
        "--snap-basename=snap_{snap_nr:04d}",
        "--membership-basename=membership_{snap_nr:04d}",
        "--output-basename=birth_{snap_nr:04d}",
        "--final-snap-nr=1",
        check=True,
    )
    run_script(
        tmp_path,
        "resort_BirthHaloCatalogueIndex.py",
        "--snap-basename=snap_{snap_nr:04d}",
        "--input-basename=birth_{snap_nr:04d}",
        "--output-basename=resorted_{snap_nr:04d}",
        "--input-snap-nr=1",
        "--output-snap-nr=0",
        check=True,
    )
    with h5py.File(tmp_path / "birth_0001.0.hdf5", "r") as file:
        assert np.array_equal(file["PartType4/BirthHaloCatalogueIndex"], [8, 5])
    with h5py.File(tmp_path / "resorted_0000.0.hdf5", "r") as file:
        assert np.array_equal(file["PartType4/BirthHaloCatalogueIndex"], [5])


@pytest.mark.parametrize(
    "script, args",
    [
        (
            "convert_eagle.py",
            ["--snap-basename=missing", "--particledata-basename=missing"]
            + ["--subfind-basename=missing", "--membership-basename=membership"]
            + ["--snap-nr=0"],
        ),
        (
            "calculate_fof_radii.py",
            ["--snap-basename=missing", "--fof-basename=missing"],
        ),
    ],
)
def test_output_directory_created_first(tmp_path, script, args):
    """
    These scripts create the output directory before reading the input files, so
    they should get as far as failing to find the input files
    """
    result = run_script(
        tmp_path,
        script,
        "--output-basename=output",
        *args,
        capture_output=True,
        text=True,
    )
    assert "missing.0.hdf5" in result.stderr
