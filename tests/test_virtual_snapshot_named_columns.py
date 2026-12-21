import h5py
import numpy as np
import pytest

from SOAP.compression.make_virtual_snapshot import make_virtual_snapshot


@pytest.mark.parametrize("snapshot_has_columns", [True, False])
def test_named_columns_from_auxiliary_file(tmp_path, snapshot_has_columns):
    """
    Check the column names from an auxiliary file are added to the virtual
    snapshot, even if the original snapshot doesn't have any named columns
    """
    snapshot = str(tmp_path / "snap.hdf5")
    auxiliary = str(tmp_path / "auxiliary.hdf5")
    output = str(tmp_path / "virtual.hdf5")
    with h5py.File(snapshot, "w") as file:
        file.create_group("Header").attrs["Virtual"] = [0]
        file["PartType0/Masses"] = np.ones(5)
        if snapshot_has_columns:
            file["SubgridScheme/NamedColumns/DustMassFractions"] = [b"Graphite"]
    with h5py.File(auxiliary, "w") as file:
        file["PartType0/SpeciesFractions"] = np.ones((5, 2))
        file["SubgridScheme/NamedColumns/SpeciesFractions"] = [b"HI", b"H2"]

    make_virtual_snapshot(snapshot, [auxiliary], output)
    with h5py.File(output, "r") as file:
        named_columns = file["SubgridScheme/NamedColumns"]
        assert list(named_columns["SpeciesFractions"]) == [b"HI", b"H2"]
        assert ("DustMassFractions" in named_columns) == snapshot_has_columns
