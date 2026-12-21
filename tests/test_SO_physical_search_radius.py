import numpy as np
import pytest
import unyt

from SOAP.core.category_filter import CategoryFilter
from SOAP.core.parameter_file import ParameterFile
from SOAP.particle_selection.halo_properties import SearchRadiusTooSmallError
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


def test_search_radius_smaller_than_physical_radius():
    """
    Check a larger search radius is requested if we have not loaded all the
    particles within the SO radius
    """
    dummy_halos = DummyHaloGenerator(0)
    args = so_calculator_args(dummy_halos, ["NumberOfDarkMatterParticles"])
    so_properties = SOProperties(*args, 50.0, "physical")
    input_halo, data = make_halo(dummy_halos, [0, 10, 20, 40])

    with pytest.raises(SearchRadiusTooSmallError):
        so_properties.calculate(input_halo, 30 * unyt.kpc, data, {})

    halo_result = {}
    so_properties.calculate(input_halo, 60 * unyt.kpc, data, halo_result)
    assert halo_result["SO/50_kpc/NumberOfDarkMatterParticles"][0] == 4

    # Halos which are skipped shouldn't require a larger search radius
    input_halo["is_central"] = 0
    so_properties.calculate(input_halo, 30 * unyt.kpc, data, {})
