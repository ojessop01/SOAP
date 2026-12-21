import numpy as np
import pytest
import unyt

from SOAP.core.parameter_file import ParameterFile

from dummy_halo_generator import DummyHaloGenerator
from test_expected_dataset_names import ALIASES, _build_calculators

GROUP_NAMES = ["BoundSubhalo", "ExclusiveSphere/50kpc", "SO/50_kpc"]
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


@pytest.mark.parametrize("dark_bands", [[4], list(range(9))])
def test_band_without_luminosity(dark_bands):
    """
    Check that luminosity weighted properties are zero for any bands where none
    of the stars have any luminosity, and that other bands are not affected
    """
    results = {}
    for remove_luminosity in [True, False]:
        dummy_halos = DummyHaloGenerator(781)
        # Fewer than 20 stars, so inertia tensors are not calculated
        position_kpc = np.random.normal(size=(15, 3))
        velocity = 100 * np.random.normal(size=(15, 3))
        stars = generate_stars(dummy_halos, position_kpc, velocity)
        if remove_luminosity:
            stars["Luminosities"][:, dark_bands] = 0
        results[remove_luminosity] = calculate_properties(dummy_halos, stars)

    for name in results[True]:
        if "LuminosityWeighted" not in name:
            continue
        value = np.asarray(results[True][name][0])
        expected = np.asarray(results[False][name][0])
        if "StellarAge" in name:
            # Only the r band is used
            assert value == (0 if 2 in dark_bands else expected)
        else:
            value, expected = value.reshape(9, -1), expected.reshape(9, -1)
            assert np.all(value[dark_bands] == 0), name
            bright_bands = [i for i in range(9) if i not in dark_bands]
            assert np.array_equal(value[bright_bands], expected[bright_bands]), name
