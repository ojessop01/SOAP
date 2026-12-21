import numpy as np
import unyt

from SOAP.core.category_filter import CategoryFilter
from SOAP.core.parameter_file import ParameterFile
from SOAP.particle_selection.projected_aperture_properties import (
    ProjectedApertureProperties,
)

from dummy_halo_generator import DummyHaloGenerator


def calculate_apertures(property_name, halo_filters, strict_halo_copy=False):
    """
    Calculate a property within projected apertures of 50 and 100 kpc for a halo
    with 1000 particles which are all within 30 kpc. Returns the value of the
    property for each of the apertures.
    """
    dummy_halos = DummyHaloGenerator(4521)
    dummy_halos.get_cell_grid().snapshot_datasets.setup_aliases({})
    parameters = ParameterFile(
        parameter_dictionary={
            "ProjectedApertureProperties": {"properties": {property_name: True}},
            "calculations": {
                "calculate_missing_properties": False,
                "strict_halo_copy": strict_halo_copy,
            },
        }
    )
    category_filter = CategoryFilter(dummy_halos.get_filters({"general": 10000}))

    input_halo, data, _, _, _, particle_numbers = dummy_halos.get_random_halo(1000)
    for ptype in data:
        position = data[ptype]["Coordinates"] - input_halo["cofp"]
        radius = np.sqrt(np.sum(position**2, axis=1))
        position *= np.minimum(1, 30 * unyt.kpc / np.maximum(radius, 1 * unyt.kpc))[
            :, None
        ]
        data[ptype]["Coordinates"] = input_halo["cofp"] + position
    halo_result = dummy_halos.get_halo_result_template(particle_numbers)
    halo_result["BoundSubhalo/EncloseRadius"] = (30 * unyt.kpc, "Enclose radius")

    radii_kpc = [50.0, 100.0]
    values = []
    for radius_kpc, halo_filter in zip(radii_kpc, halo_filters):
        aperture = ProjectedApertureProperties(
            dummy_halos.get_cell_grid(),
            parameters,
            radius_kpc,
            None,
            category_filter,
            halo_filter,
            radii_kpc,
        )
        aperture.calculate(input_halo, 1 * unyt.Mpc, data, halo_result)
        values.append(halo_result[f"{aperture.group_name}/projx/{property_name}"][0])
    return values


def test_halo_filter_applied_when_copying():
    """
    If all the bound particles are within the previous aperture then we copy
    the values across. Check this isn't done for halos which don't pass the
    filter of the larger aperture.
    """
    # The halo has fewer particles than required by the "general" filter
    small, large = calculate_apertures("TotalMass", ["basic", "general"])
    assert small > 0
    assert large == 0

    small, large = calculate_apertures("TotalMass", ["basic", "basic"])
    assert small > 0
    assert large == small
