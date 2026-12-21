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


@pytest.mark.parametrize("nu_radius_kpc", [20, 80])
def test_noise_suppressed_neutrino_mass(nu_radius_kpc):
    """
    The noise suppressed neutrino mass includes the mean neutrino density, even
    if there are no neutrino particles within the SO radius
    """
    dummy_halos = DummyHaloGenerator(0)
    names = ["NumberOfNeutrinoParticles", "NoiseSuppressedNeutrinoMass"]
    args = so_calculator_args(dummy_halos, names)
    so_properties = SOProperties(*args, 50.0, "physical")
    input_halo, data = make_halo(dummy_halos, [0, 20, 40, 60])
    _, nu_data = make_halo(dummy_halos, [nu_radius_kpc])
    data["PartType6"] = {
        "Coordinates": nu_data["PartType1"]["Coordinates"],
        "Masses": nu_data["PartType1"]["Masses"],
        "Weights": unyt.unyt_array([-0.1], "dimensionless"),
    }
    halo_result = {}
    so_properties.calculate(input_halo, 100 * unyt.kpc, data, halo_result)

    nr_part = int(nu_radius_kpc < 50)
    assert halo_result[f"SO/50_kpc/{names[0]}"][0] == nr_part
    volume = 4 / 3 * np.pi * (50 * unyt.kpc) ** 3
    background = (so_properties.cosmology["nu_density"] * volume).to_value("Msun")
    mass = halo_result[f"SO/50_kpc/{names[1]}"][0].to_value("Msun")
    np.testing.assert_allclose(mass, background - 1e9 * nr_part, rtol=1e-5)
