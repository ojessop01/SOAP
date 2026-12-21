import numpy as np
import pytest
import unyt

from SOAP.core.category_filter import CategoryFilter
from SOAP.core.parameter_file import ParameterFile
from SOAP.particle_selection.SO_properties import (
    RadiusMultipleSOProperties,
    SOProperties,
)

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


@pytest.mark.parametrize("so_args", [(200.0, "crit"), (50.0, "physical")])
def test_single_particle(so_args):
    """
    We can't determine the density profile if the only particle is at the centre
    """
    dummy_halos = DummyHaloGenerator(0)
    args = so_calculator_args(dummy_halos, ["SORadius", "TotalMass"])
    so_properties = SOProperties(*args, *so_args)
    input_halo, data = make_halo(dummy_halos, [0])
    halo_result = {}
    so_properties.calculate(input_halo, 100 * unyt.kpc, data, halo_result)
    assert halo_result[f"{so_properties.group_name}/SORadius"][0] == 0
    assert halo_result[f"{so_properties.group_name}/TotalMass"][0] == 0


def test_multiple_of_undefined_radius():
    """
    Check the case where the radius of the SO we want a multiple of is zero,
    e.g. because the halo didn't pass the filter for that SO
    """
    dummy_halos = DummyHaloGenerator(0)
    args = so_calculator_args(dummy_halos, ["SORadius", "TotalMass"])
    so_properties = RadiusMultipleSOProperties(*args, 500.0, 5.0, "crit")
    input_halo, data = make_halo(dummy_halos, [0, 10, 20])
    halo_result = {"SO/500_crit/SORadius": (0 * unyt.kpc, "Parent SO radius")}
    so_properties.calculate(input_halo, 100 * unyt.kpc, data, halo_result)
    assert halo_result["SO/5xR_500_crit/SORadius"][0] == 0
    assert halo_result["SO/5xR_500_crit/TotalMass"][0] == 0
