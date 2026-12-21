import h5py
import numpy as np
import pytest

from SOAP.compression.extract_filters import extract_filters


@pytest.mark.parametrize("ptypes", [[1], [0, 1, 4, 5]])
def test_extract_filters(tmp_path, ptypes):
    """
    Check we can extract filters from files which don't have all particle types
    """
    filename = tmp_path / "snap_0000.0.hdf5"
    with h5py.File(filename, "w") as file:
        for ptype in ptypes:
            group = file.create_group(f"PartType{ptype}")
            for name, filter_name in [("Masses", "FMantissa9"), ("IDs", "None")]:
                dset = group.create_dataset(name, data=np.ones(10), compression="gzip")
                dset.attrs["Lossy compression filter"] = np.bytes_(filter_name)
    filters = extract_filters(filename)
    assert list(filters) == ["FMantissa9"]
