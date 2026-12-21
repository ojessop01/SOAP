"""
Particle types can be missing from individual snapshot files if there are only
a few particles of that type, e.g. stars at high redshift
"""

from types import SimpleNamespace

import h5py
from mpi4py import MPI
import numpy as np
import pytest

from SOAP.core.snapshot_datasets import SnapshotDatasets
from SOAP.core.swift_cells import SWIFTCellGrid


@pytest.fixture
def filenames(tmp_path):
    """
    Write snapshot and membership files where the stars are only in the second
    snapshot file. The membership files always contain all particle types.
    """
    snap_filename = str(tmp_path / "snap.{file_nr}.hdf5")
    membership_filename = str(tmp_path / "membership.{file_nr}.hdf5")
    nr_part = {"PartType1": [3, 2], "PartType4": [0, 1]}
    for file_nr in range(2):
        with h5py.File(snap_filename.format(file_nr=file_nr), "w") as file:
            header = file.create_group("Header")
            header.attrs["NumFilesPerSnapshot"] = [2]
            header.attrs["NumPart_Total"] = np.array([0, 5, 0, 0, 1], dtype=np.uint32)
            header.attrs["NumPart_Total_HighWord"] = np.zeros(5, dtype=np.uint32)
            file["SubgridScheme/NamedColumns/Luminosities"] = [b"GAMA_u", b"GAMA_g"]
            for ptype in nr_part:
                if nr_part[ptype][file_nr] > 0:
                    file[f"{ptype}/Masses"] = np.ones(nr_part[ptype][file_nr])
            if file_nr == 1:
                file["PartType4/Luminosities"] = np.ones((1, 2))
        with h5py.File(membership_filename.format(file_nr=file_nr), "w") as file:
            for ptype in nr_part:
                file[f"{ptype}/GroupNr_bound"] = np.ones(nr_part[ptype][file_nr])
    return snap_filename, membership_filename


def test_snapshot_datasets(filenames):
    snapshot_datasets = SnapshotDatasets(list(filenames))
    assert snapshot_datasets.datasets_in_file == {
        "PartType1": {"Masses", "GroupNr_bound"},
        "PartType4": {"Masses", "Luminosities", "GroupNr_bound"},
    }
    column_index = snapshot_datasets.get_column_index(
        "PartType4/Luminosities", "GAMA_g"
    )
    assert column_index == 1


def test_verify_extra_input(filenames):
    snap_filename, membership_filename = filenames
    cellgrid = SimpleNamespace(
        nr_files=2,
        snap_filename=snap_filename,
        snap_metadata={"PartType1": {"Masses": None}, "PartType4": {"Masses": None}},
        extra_filenames=[membership_filename],
        extra_metadata=[
            {"PartType1": {"GroupNr_bound": None}, "PartType4": {"GroupNr_bound": None}}
        ],
    )
    # Aborts if the particle numbers are not consistent
    SWIFTCellGrid.verify_extra_input(cellgrid, MPI.COMM_WORLD)
