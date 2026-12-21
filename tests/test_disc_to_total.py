import numpy as np
import unyt

from SOAP.core.parameter_file import ParameterFile

from dummy_halo_generator import DummyHaloGenerator
from test_expected_dataset_names import ALIASES, _build_calculators

GROUP_NAMES = ["BoundSubhalo", "ExclusiveSphere/50kpc"]
HALO_CENTRE = np.array([50.0, 50.0, 50.0])


def calculate_properties(dummy_halos, stars):
    """
    Calculate the properties of a halo which only contains the given stars, for
    each of the halo types which are listed in GROUP_NAMES. Floating point errors
    are treated in the same way as in compute_halo_properties.py
    """
    cellgrid = dummy_halos.get_cell_grid()
    parameters = ParameterFile(parameter_dictionary={"aliases": ALIASES})
    cellgrid.snapshot_datasets.setup_aliases(parameters.get_aliases())
    calculators = _build_calculators(dummy_halos, parameters)
    nr_part = stars["Masses"].shape[0]
    input_halo = {
        "cofp": HALO_CENTRE * cellgrid.boxsize.units,
        "index": 1,
        "is_central": 1,
        "nr_bound_part": nr_part,
    }
    particle_numbers = {f"PartType{i}": 0 for i in [0, 1, 4, 5]}
    particle_numbers["PartType4"] = nr_part
    halo_result = dummy_halos.get_halo_result_template(particle_numbers)
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        for group_name in GROUP_NAMES:
            calculators[group_name].calculate(
                input_halo, 1 * unyt.Mpc, {"PartType4": stars}, halo_result
            )
    return halo_result


def generate_stars(dummy_halos, position_kpc, velocity):
    """
    Take the first few stars from a random halo, and set their positions and
    velocities relative to the halo centre
    """
    _, data, _, _, _, _ = dummy_halos.get_random_halo(1000)
    nr_part = len(position_kpc)
    stars = {name: arr[:nr_part].copy() for name, arr in data["PartType4"].items()}
    stars["GroupNr_bound"][:] = 1
    length_unit = dummy_halos.get_cell_grid().boxsize.units
    stars["Coordinates"] = HALO_CENTRE * length_unit + unyt.unyt_array(
        position_kpc, "kpc", registry=dummy_halos.unit_registry
    )
    stars["Velocities"][:] = velocity * stars["Velocities"].units
    return stars


DISC_TO_TOTAL_NAMES = [
    "DiscToTotalStellarMassFraction",
    "DiscToTotalLuminosityRatioLuminosityWeighted",
    "DiscToTotalMassRatioLuminosityWeighted",
]


def test_no_rotation():
    """
    Check we don't class a single star, or stars which all have the same
    velocity, as a disc
    """
    for nr_part in [1, 2]:
        dummy_halos = DummyHaloGenerator(781)
        position_kpc = np.array([[0.0, 0.0, 1.0], [0.0, 2.0, -1.0]])[:nr_part]
        stars = generate_stars(dummy_halos, position_kpc, 100 * np.ones((nr_part, 3)))
        stars["Masses"][:] = stars["Masses"][0]
        halo_result = calculate_properties(dummy_halos, stars)
        for group_name in GROUP_NAMES:
            for name in DISC_TO_TOTAL_NAMES:
                assert np.all(halo_result[f"{group_name}/{name}"][0] == 0)


def test_rotating_disc():
    """
    Check the values for a disc where one in four of the stars counterrotates
    """
    dummy_halos = DummyHaloGenerator(781)
    phi = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    position_kpc = np.stack([np.cos(phi), np.sin(phi), 0 * phi], axis=1)
    velocity = 100 * np.stack([-np.sin(phi), np.cos(phi), 0 * phi], axis=1)
    velocity[[0, 4]] *= -1
    stars = generate_stars(dummy_halos, position_kpc, velocity)
    stars["Masses"][:] = stars["Masses"][0]
    stars["Luminosities"][:] = 1
    halo_result = calculate_properties(dummy_halos, stars)
    for group_name in GROUP_NAMES:
        for name in DISC_TO_TOTAL_NAMES:
            ratio = halo_result[f"{group_name}/{name}"][0]
            np.testing.assert_allclose(ratio, 0.5, rtol=1e-5)
