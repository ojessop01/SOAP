import numpy as np
import pytest
import unyt

from SOAP.core.category_filter import CategoryFilter
from SOAP.core.parameter_file import ParameterFile
from SOAP.particle_selection.SO_properties import SOProperties

from dummy_halo_generator import DummyHaloGenerator


def make_halo(dummy_halos, radius_kpc):
    """
    Create a central halo containing dark matter particles, which all have a
    mass of 1e10 Msun, at the given distances from the halo centre
    """
    registry = dummy_halos.unit_registry
    nr_part = len(radius_kpc)
    centre = unyt.unyt_array([50.0, 50.0, 50.0], "snap_length", registry=registry)
    position = unyt.unyt_array(np.zeros((nr_part, 3)), "kpc", registry=registry)
    position[:, 0] = radius_kpc
    ids = unyt.unyt_array(
        np.ones(nr_part, dtype=np.int32), "dimensionless", registry=registry
    )
    data = {
        "PartType1": {
            "Coordinates": centre + position,
            "FOFGroupIDs": ids.copy(),
            "GroupNr_bound": ids.copy(),
            "Masses": unyt.unyt_array(
                1e10 * np.ones(nr_part), "Msun", registry=registry
            ),
            "Velocities": unyt.unyt_array(
                np.zeros((nr_part, 3)), "snap_length/snap_time", registry=registry
            ),
        }
    }
    input_halo = {"cofp": centre, "index": 1, "is_central": 1}
    return input_halo, data


def so_calculator_args(dummy_halos, properties):
    """
    Arguments shared by all the SO calculators
    """
    dummy_halos.get_cell_grid().snapshot_datasets.setup_aliases({})
    parameters = ParameterFile(
        parameter_dictionary={
            "SOProperties": {"properties": {name: True for name in properties}},
            "calculations": {"calculate_missing_properties": False},
        }
    )
    return (
        dummy_halos.get_cell_grid(),
        parameters,
        dummy_halos.get_recently_heated_gas_filter(),
        CategoryFilter({}),
        "basic",
    )


@pytest.mark.parametrize(
    "radius_kpc, expected",
    [
        # Only the central particle is within 50kpc. The mass profile
        # increases linearly from the centre to the next particle
        ([0, 200], 1.25),
        ([0, 0, 200], 2.25),
        # Same as above, but there is also a particle between the two
        ([0, 40, 200], 2.0625),
        # All the particles are within 50kpc
        ([0, 40], 2),
    ],
)
def test_mass_within_physical_radius(radius_kpc, expected):
    """
    Check the total mass of an SO with a fixed physical radius of 50 kpc. The
    mass is found by interpolating the cumulative mass profile, with an offset
    due to the particles at the centre.
    """
    dummy_halos = DummyHaloGenerator(0)
    args = so_calculator_args(dummy_halos, ["TotalMass"])
    so_properties = SOProperties(*args, 50.0, "physical")
    so_properties.cosmology["nu_density"] *= 0
    input_halo, data = make_halo(dummy_halos, radius_kpc)
    halo_result = {}
    so_properties.calculate(input_halo, 500 * unyt.kpc, data, halo_result)
    mass = halo_result["SO/50_kpc/TotalMass"][0]
    np.testing.assert_allclose(mass.to_value("Msun"), 1e10 * expected, rtol=1e-6)
