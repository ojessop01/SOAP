import warnings

import h5py
import numpy as np

from SOAP.catalogue_readers.read_swift_fof import (
    DEFAULT_NULL_FOF_ID,
    read_swift_fof_groupnr,
)


def test_particle_type_missing_from_first_file(tmp_path):
    """
    Check we read the FOF IDs of all particle types, including those which are
    not present in the first snapshot file. Neutrinos don't have any FOF IDs.
    """
    fof_ids = [
        {"PartType1": [1, 2, DEFAULT_NULL_FOF_ID]},
        {"PartType1": [2], "PartType4": [1], "PartType6": None},
    ]
    filename_format = str(tmp_path / "snap.{file_nr}.hdf5")
    next_id = 0
    for file_nr in range(2):
        with h5py.File(filename_format.format(file_nr=file_nr), "w") as file:
            header = file.create_group("Header")
            header.attrs["NumFilesPerSnapshot"] = [2]
            header.attrs["NumPartTypes"] = [7]
            header.attrs["NumPart_Total"] = np.array([0, 4, 0, 0, 1, 0, 1])
            header.attrs["NumPart_Total_HighWord"] = np.zeros(7, dtype=np.uint32)
            for ptype, group_nr in fof_ids[file_nr].items():
                nr_part = 1 if group_nr is None else len(group_nr)
                file[f"{ptype}/ParticleIDs"] = np.arange(next_id, next_id + nr_part)
                next_id += nr_part
                if group_nr is not None:
                    file[f"{ptype}/FOFGroupIDs"] = group_nr

    # Catch deprecation warning from VirgoDC
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        nr_halos, ids, grnr = read_swift_fof_groupnr(filename_format)
    assert nr_halos == 3
    assert np.array_equal(ids, [0, 1, 3, 4])
    assert np.array_equal(grnr, [1, 2, 2, 1])
