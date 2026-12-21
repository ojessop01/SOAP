import h5py
import numpy as np

from SOAP.compression.create_empty_SOAP_catalogue import H5copier

NR_CELLS = 8


def test_metadata_is_copied(tmp_path):
    """
    Check the halo properties are empty, but that we keep the datasets which
    have a size that doesn't depend on the number of halos
    """
    column_names = np.array([b"GAMA_u", b"GAMA_g"])
    centres = np.random.random((NR_CELLS, 3))
    with h5py.File(tmp_path / "reference.hdf5", "w") as file:
        file["BoundSubhalo/TotalMass"] = np.ones(20)
        file["BoundSubhalo/CentreOfMass"] = np.ones((20, 3))
        file["Cells/Centres"] = centres
        file["Cells/Counts/Subhalos"] = np.arange(NR_CELLS)
        file["Cells/Files/Subhalos"] = np.zeros(NR_CELLS)
        file["Cells/OffsetsInFile/Subhalos"] = np.arange(NR_CELLS)
        file["SubgridScheme/NamedColumns/StellarLuminosity"] = column_names

    with (
        h5py.File(tmp_path / "reference.hdf5", "r") as ifile,
        h5py.File(tmp_path / "snapshot.hdf5", "w") as snapfile,
        h5py.File(tmp_path / "output.hdf5", "w") as ofile,
    ):
        ifile.visititems(H5copier(ifile, snapfile, ofile, 0))

    with h5py.File(tmp_path / "output.hdf5", "r") as file:
        assert file["BoundSubhalo/TotalMass"].shape == (0,)
        assert file["BoundSubhalo/CentreOfMass"].shape == (0, 3)
        assert np.array_equal(file["Cells/Centres"], centres)
        for name in ["Counts", "Files", "OffsetsInFile"]:
            assert np.array_equal(file[f"Cells/{name}/Subhalos"], np.zeros(NR_CELLS))
        assert np.array_equal(
            file["SubgridScheme/NamedColumns/StellarLuminosity"], column_names
        )
