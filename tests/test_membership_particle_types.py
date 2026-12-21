import warnings

import h5py
import numpy as np

from SOAP.group_membership import compute_membership


def write_snapshot(filename_format):
    """
    Write a snapshot made up of two files, where the only star is in the second
    file. There are no black holes, but the datasets do exist.
    """
    ids = [
        {"PartType1": [1, 2, 3], "PartType5": []},
        {"PartType1": [4, 5], "PartType4": [6], "PartType5": []},
    ]
    nr_part = np.zeros((2, 7), dtype=np.uint32)
    for file_nr in range(2):
        for ptype in ids[file_nr]:
            nr_part[file_nr, int(ptype[-1])] = len(ids[file_nr][ptype])
    for file_nr in range(2):
        with h5py.File(filename_format.format(file_nr=file_nr), "w") as file:
            header = file.create_group("Header")
            header.attrs["BoxSize"] = [1.0, 1.0, 1.0]
            header.attrs["Dimension"] = [3]
            header.attrs["NumFilesPerSnapshot"] = [2]
            header.attrs["NumPartTypes"] = [7]
            header.attrs["NumPart_ThisFile"] = nr_part[file_nr]
            header.attrs["NumPart_Total"] = nr_part.sum(axis=0, dtype=np.uint32)
            header.attrs["NumPart_Total_HighWord"] = np.zeros(7, dtype=np.uint32)
            header.attrs["Redshift"] = [10.0]
            header.attrs["RunName"] = "test"
            header.attrs["Scale-factor"] = [1 / 11]
            for ptype, ptype_ids in ids[file_nr].items():
                file[f"{ptype}/ParticleIDs"] = np.array(ptype_ids, dtype=np.int64)


def write_halo_catalogue(filename):
    """
    Write an HBTplus catalogue containing a single subhalo
    """
    with h5py.File(filename, "w") as file:
        file["NumberOfFiles"] = [1]
        file["Subhalos"] = np.array(
            [(0, 3)], dtype=[("TrackId", np.int64), ("Nbound", np.int64)]
        )
        dset = file.create_dataset(
            "SubhaloParticles", (1,), dtype=h5py.vlen_dtype(np.int64)
        )
        dset[0] = np.array([6, 2, 4])


def test_particle_type_missing_from_first_file(tmp_path):
    """
    Check we calculate the membership of all particle types, including those
    which are not present in the first snapshot file
    """
    write_snapshot(str(tmp_path / "snap.{file_nr}.hdf5"))
    write_halo_catalogue(tmp_path / "hbt.0.hdf5")
    args = {
        "Parameters": {"snap_nr": 0},
        "Snapshots": {"filename": str(tmp_path / "snap.{file_nr}.hdf5")},
        "HaloFinder": {"type": "HBTplus", "filename": str(tmp_path / "hbt")},
        "GroupMembership": {"filename": str(tmp_path / "membership.{file_nr}.hdf5")},
    }
    # Catch deprecation warning from VirgoDC
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        compute_membership(args)

    expected = [
        {"PartType1": [-1, 0, -1], "PartType4": [], "PartType5": []},
        {"PartType1": [0, -1], "PartType4": [0], "PartType5": []},
    ]
    for file_nr in range(2):
        with h5py.File(tmp_path / f"membership.{file_nr}.hdf5", "r") as file:
            for ptype, group_nr in expected[file_nr].items():
                assert np.array_equal(file[f"{ptype}/GroupNr_bound"], group_nr)
