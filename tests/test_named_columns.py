import h5py
import numpy as np

from SOAP.core.snapshot_datasets import SnapshotDatasets


def write_file(filename, datasets, column_names):
    with h5py.File(filename, "w") as file:
        header = file.create_group("Header")
        header.attrs["NumFilesPerSnapshot"] = [1]
        header.attrs["NumPart_Total"] = np.zeros(7, dtype=np.uint32)
        header.attrs["NumPart_Total_HighWord"] = np.zeros(7, dtype=np.uint32)
        for dset in datasets:
            file[dset] = np.ones((10, len(column_names)))
        file["SubgridScheme/NamedColumns/ElementMassFractions"] = column_names


def test_extra_input_only_replaces_its_own_columns(tmp_path):
    """
    The column names from an extra-input file should be used for the datasets
    it contains, but not for datasets of other particle types which have the
    same name.
    """
    snap_filename = str(tmp_path / "snap.hdf5")
    extra_filename = str(tmp_path / "extra.hdf5")
    gas, stars = "PartType0/ElementMassFractions", "PartType4/ElementMassFractions"
    write_file(snap_filename, [gas, stars], [b"Hydrogen", b"Helium", b"Carbon"])
    write_file(extra_filename, [gas], [b"Carbon", b"Hydrogen"])

    datasets = SnapshotDatasets([snap_filename, extra_filename])
    assert datasets.named_columns[gas] == {"Carbon": 0, "Hydrogen": 1}
    assert datasets.named_columns[stars] == {"Hydrogen": 0, "Helium": 1, "Carbon": 2}
