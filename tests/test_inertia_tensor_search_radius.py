"""
Check a larger search radius is requested when the ellipsoid used to compute
an iterative inertia tensor extends beyond the region which has been loaded
"""

import numpy as np
import pytest
import unyt

from SOAP.core.category_filter import CategoryFilter
from SOAP.core.parameter_file import ParameterFile
from SOAP.particle_selection.aperture_properties import (
    ExclusiveSphereProperties,
    InclusiveSphereProperties,
)
from SOAP.particle_selection.halo_properties import SearchRadiusTooSmallError
from SOAP.property_calculation.inertia_tensors import get_inertia_tensor_mass_weighted
from SOAP.property_calculation.stellar_age_calculator import StellarAgeCalculator

from dummy_halo_generator import DummyHaloGenerator

NR_PART = 1000
RADIUS = 10 * unyt.kpc


def generate_elongated_halo():
    rng = np.random.default_rng(1)
    position = rng.normal(size=(NR_PART, 3)) * np.array([20, 5, 5])
    return position


def test_ellipsoid_larger_than_search_radius():
    position = unyt.unyt_array(generate_elongated_halo(), "kpc")
    mass = unyt.unyt_array(np.ones(NR_PART), "Msun")

    # The sphere is within the search radius, but the final ellipsoid is not
    search_radius = 1.05 * RADIUS
    with pytest.raises(SearchRadiusTooSmallError):
        get_inertia_tensor_mass_weighted(mass, position, RADIUS, search_radius)

    # Particles outside a large enough search radius don't change the tensor
    search_radius = 4 * RADIUS
    mask = np.sqrt(np.sum(position**2, axis=1)) < search_radius
    assert np.sum(mask) < NR_PART
    np.testing.assert_allclose(
        get_inertia_tensor_mass_weighted(
            mass[mask], position[mask], RADIUS, search_radius
        ),
        get_inertia_tensor_mass_weighted(mass, position, RADIUS),
    )


@pytest.mark.parametrize(
    "aperture_type", [InclusiveSphereProperties, ExclusiveSphereProperties]
)
@pytest.mark.parametrize(
    "property_name", ["StellarInertiaTensor", "StellarInertiaTensorLuminosityWeighted"]
)
def test_aperture_search_radius(aperture_type, property_name):
    """
    Exclusive apertures only use bound particles, which are always loaded, and
    so don't need to increase the search radius
    """
    dummy_halos = DummyHaloGenerator(5823)
    cellgrid = dummy_halos.get_cell_grid()
    cellgrid.snapshot_datasets.setup_aliases({})
    parameters = ParameterFile(
        parameter_dictionary={
            "ApertureProperties": {"properties": {property_name: True}},
            "calculations": {"calculate_missing_properties": False},
        }
    )
    aperture = aperture_type(
        cellgrid,
        parameters,
        10.0,
        None,
        dummy_halos.get_recently_heated_gas_filter(),
        StellarAgeCalculator(cellgrid),
        dummy_halos.get_cold_dense_gas_filter(),
        CategoryFilter(dummy_halos.get_filters({})),
        "basic",
        [10.0],
    )

    # Replace the stars of a random halo with an elongated distribution
    input_halo, data, _, _, _, particle_numbers = dummy_halos.get_random_halo(5000)
    stars = {name: data["PartType4"][name][:NR_PART] for name in data["PartType4"]}
    stars["GroupNr_bound"][:] = input_halo["index"]
    position = unyt.unyt_array(
        generate_elongated_halo(), "kpc", registry=dummy_halos.unit_registry
    )
    stars["Coordinates"] = input_halo["cofp"] + position
    halo_result = dummy_halos.get_halo_result_template(particle_numbers)

    args = (input_halo, 1.05 * RADIUS, {"PartType4": stars}, halo_result)
    if aperture_type is InclusiveSphereProperties:
        with pytest.raises(SearchRadiusTooSmallError):
            aperture.calculate(*args)
    else:
        aperture.calculate(*args)
        assert np.any(halo_result[f"ExclusiveSphere/10kpc/{property_name}"][0] != 0)
