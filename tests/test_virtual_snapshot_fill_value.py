import os

import h5py
import numpy as np

from SOAP.compression.make_virtual_snapshot import make_virtual_snapshot


def test_missing_membership_file(tmp_path):
    """
    Particles should be assigned the fill value if the membership file they are
    in is missing, as an index of zero would mean they are bound to a halo
    """
    snapshot = str(tmp_path / "snap.hdf5")
    layout = h5py.VirtualLayout(shape=(4,), dtype=np.float32)
    for file_nr in range(2):
        filename = str(tmp_path / f"snap.{file_nr}.hdf5")
        with h5py.File(filename, "w") as file:
            file["PartType1/Masses"] = np.ones(2, dtype=np.float32)
        layout[2 * file_nr : 2 * (file_nr + 1)] = h5py.VirtualSource(
            filename, "PartType1/Masses", shape=(2,)
        )
        with h5py.File(tmp_path / f"membership.{file_nr}.hdf5", "w") as file:
            file["PartType1/GroupNr_bound"] = np.array([5, 6], dtype=np.int32)
    with h5py.File(snapshot, "w") as file:
        file.create_group("Header").attrs["Virtual"] = [1]
        file.create_group("PartType1").create_virtual_dataset("Masses", layout)

    membership = str(tmp_path / "membership.{file_nr}.hdf5")
    output = str(tmp_path / "virtual.hdf5")
    make_virtual_snapshot(snapshot, [membership], output)

    os.remove(membership.format(file_nr=1))
    with h5py.File(output, "r") as file:
        assert np.array_equal(file["PartType1/Masses"], [1, 1, 1, 1])
        for name in ["GroupNr_bound", "HaloCatalogueIndex"]:
            assert np.array_equal(file[f"PartType1/{name}"], [5, 6, -999, -999])
