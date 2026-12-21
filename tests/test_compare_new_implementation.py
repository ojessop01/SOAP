import os
import sys

import h5py
import numpy as np
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "misc"))
import compare_new_implementation


@pytest.mark.parametrize("shape", [(4,), (4, 3), ()])
def test_mismatch_percentage(tmp_path, capsys, shape):
    """
    Check the percentage of values which differ for scalar and vector datasets
    """
    with (
        h5py.File(tmp_path / "old.hdf5", "w") as old_file,
        h5py.File(tmp_path / "new.hdf5", "w") as new_file,
    ):
        old_file["dset"] = np.zeros(shape)
        new_file["dset"] = np.ones(shape)
        compare_new_implementation.test_dataset_values(old_file, new_file)
    assert "100.00000% of all" in capsys.readouterr().out
