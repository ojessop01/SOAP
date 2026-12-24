import os
import sys
import warnings

import h5py
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "misc"))
from get_evolution_HBT_tracks import get_SOAP_property_evolution


def test_track_missing_from_catalogue(tmp_path):
    """
    Check the properties of a subhalo are zero for snapshots where it doesn't
    exist, e.g. because it hasn't formed yet
    """
    track_ids = [[3, 1], [2, 1, 3]]
    filenames = [str(tmp_path / f"halo_properties_{i:04d}.hdf5") for i in range(2)]
    for filename, track_id in zip(filenames, track_ids):
        with h5py.File(filename, "w") as file:
            file.create_group("Header").attrs["Redshift"] = [0.0]
            file["InputHalos/HBTplus/TrackId"] = track_id
            file["BoundSubhalo/TotalMass"] = 10.0 * np.array(track_id)
            file["BoundSubhalo/CentreOfMass"] = np.outer(track_id, [1.0, 2.0, 3.0])

    properties = [
        "InputHalos/HBTplus/TrackId",
        "BoundSubhalo/TotalMass",
        "BoundSubhalo/CentreOfMass",
    ]
    # Catch deprecation warning from VirgoDC
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        _, evolution = get_SOAP_property_evolution(
            filenames, np.array([1, 2]), properties
        )
    evolution = {name: np.concatenate(evolution[name]) for name in properties}
    # The first dimension is the snapshot, the second is the subhalo
    assert np.array_equal(evolution[properties[0]], [[1, 0], [1, 2]])
    assert np.array_equal(evolution[properties[1]], [[10, 0], [10, 20]])
    assert np.array_equal(
        evolution[properties[2]], [[[1, 2, 3], [0, 0, 0]], [[1, 2, 3], [2, 4, 6]]]
    )


def test_other_tracks_are_not_affected(tmp_path):
    """
    Check we get the correct properties for the subhalos which are in the
    catalogue if some of the other subhalos we request are not
    """
    filename = str(tmp_path / "halo_properties_0000.hdf5")
    track_ids = np.arange(1, 11)
    with h5py.File(filename, "w") as file:
        file.create_group("Header").attrs["Redshift"] = [0.0]
        file["InputHalos/HBTplus/TrackId"] = track_ids
        file["BoundSubhalo/TotalMass"] = 10.0 * track_ids

    properties = ["InputHalos/HBTplus/TrackId", "BoundSubhalo/TotalMass"]
    requested = np.array([0, 3, 5, 9, 20, 30])
    # Catch deprecation warning from VirgoDC
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        _, evolution = get_SOAP_property_evolution([filename], requested, properties)
    present = np.isin(requested, track_ids)
    for name, factor in zip(properties, [1, 10]):
        values = np.concatenate(evolution[name]).ravel()
        assert np.array_equal(values[present], factor * requested[present])
        assert np.all(values[~present] == 0)
