import os
import sys
import warnings

import h5py
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "misc"))
from reorder_swift_fof import reorder_swift_fof

PARTICLE_IDS = {"PartType0": [1, 2, 3], "PartType1": [4, 5], "PartType4": [6]}


def write_snapshot(filename, reverse, write_fof_ids):
    with h5py.File(filename, "w") as file:
        nr_part = np.zeros(7, dtype=np.uint32)
        for ptype, ids in PARTICLE_IDS.items():
            nr_part[int(ptype[-1])] = len(ids)
            ids = np.array(ids)[::-1] if reverse else np.array(ids)
            file[f"{ptype}/ParticleIDs"] = ids
            if write_fof_ids:
                file[f"{ptype}/FOFGroupIDs"] = 10 * ids
        header = file.create_group("Header")
        header.attrs["NumPartTypes"] = [7]
        header.attrs["NumFilesPerSnapshot"] = [1]
        header.attrs["NumPart_Total"] = nr_part
        header.attrs["NumPart_Total_HighWord"] = np.zeros(7, dtype=np.uint32)


def test_all_particle_types_in_output(tmp_path):
    """
    Check the output contains the reordered FOF IDs of every particle type
    """
    write_snapshot(tmp_path / "snap1_0000.0.hdf5", False, True)
    write_snapshot(tmp_path / "snap2_0000.0.hdf5", True, False)
    names = [
        str(tmp_path / f"{name}_{{snap_nr:04d}}.{{file_nr}}.hdf5")
        for name in ["snap1", "snap2", "output"]
    ]
    # Catch deprecation warning from VirgoDC
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        reorder_swift_fof(names[0], names[1], 0, names[2])

    with h5py.File(tmp_path / "output_0000.0.hdf5", "r") as file:
        assert set(file) == set(PARTICLE_IDS)
        for ptype, ids in PARTICLE_IDS.items():
            assert np.array_equal(file[f"{ptype}/ParticleIDs"], ids[::-1])
            assert np.array_equal(
                file[f"{ptype}/FOFGroupIDs"], 10 * np.array(ids[::-1])
            )
