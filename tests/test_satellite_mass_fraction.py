import numpy as np
import pytest
import unyt

from SOAP.core.category_filter import CategoryFilter
from SOAP.core.parameter_file import ParameterFile
from SOAP.catalogue_readers.read_swift_fof import DEFAULT_NULL_FOF_ID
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


@pytest.mark.parametrize("parameter", [None, b"1073741824"])
@pytest.mark.parametrize("central_in_fof", [True, False])
def test_satellite_mass_fraction(parameter, central_in_fof):
    """
    Particles which aren't in a FOF group all have the same FOF ID. Check
    that a hostless halo doesn't have other hostless halos as satellites.
    """
    null_fof_id = DEFAULT_NULL_FOF_ID
    dummy_halos = DummyHaloGenerator(0)
    if parameter is not None:
        null_fof_id = int(parameter)
        parameters = dummy_halos.get_cell_grid().parameters
        parameters["FOF:group_id_default"] = parameter
    args = so_calculator_args(
        dummy_halos, ["MassFractionSatellites", "MassFractionExternal"]
    )
    so_properties = SOProperties(*args, 50.0, "physical")
    so_properties.cosmology["nu_density"] *= 0

    # Two particles bound to this halo, and two bound to another subhalo
    # which has the same FOF ID
    input_halo, data = make_halo(dummy_halos, [0, 10, 20, 30])
    data["PartType1"]["GroupNr_bound"][2:] = 2
    if not central_in_fof:
        data["PartType1"]["FOFGroupIDs"][:] = null_fof_id
    halo_result = {}
    so_properties.calculate(input_halo, 100 * unyt.kpc, data, halo_result)
    satellites = halo_result["SO/50_kpc/MassFractionSatellites"][0]
    external = halo_result["SO/50_kpc/MassFractionExternal"][0]
    np.testing.assert_allclose(satellites, 0.5 if central_in_fof else 0)
    np.testing.assert_allclose(external, 0 if central_in_fof else 0.5)
