"""
Check the positions of black holes are within the box
"""

import numpy as np
import pytest
import unyt

from SOAP.core.category_filter import CategoryFilter
from SOAP.core.parameter_file import ParameterFile
from SOAP.particle_selection.aperture_properties import ExclusiveSphereProperties
from SOAP.particle_selection.projected_aperture_properties import (
    ProjectedApertureProperties,
)
from SOAP.particle_selection.SO_properties import SOProperties
from SOAP.particle_selection.subhalo_properties import SubhaloProperties
from SOAP.property_calculation.stellar_age_calculator import StellarAgeCalculator

from dummy_halo_generator import DummyHaloGenerator

PROPERTY_NAME = "MostMassiveBlackHolePosition"


def build_calculator(halo_type, dummy_halos):
    cellgrid = dummy_halos.get_cell_grid()
    cellgrid.snapshot_datasets.setup_aliases({})
    parameters = ParameterFile(
        parameter_dictionary={
            f"{halo_type}Properties": {"properties": {PROPERTY_NAME: True}},
            "calculations": {"calculate_missing_properties": False},
        }
    )
    gas_filter = dummy_halos.get_recently_heated_gas_filter()
    age_calculator = StellarAgeCalculator(cellgrid)
    category_filter = CategoryFilter({})
    if halo_type == "Subhalo":
        return SubhaloProperties(
            cellgrid, parameters, gas_filter, age_calculator, category_filter
        )
    elif halo_type == "Aperture":
        return ExclusiveSphereProperties(
            cellgrid,
            parameters,
            50.0,
            None,
            gas_filter,
            age_calculator,
            dummy_halos.get_cold_dense_gas_filter(),
            category_filter,
            "basic",
            [50.0],
        )
    elif halo_type == "ProjectedAperture":
        return ProjectedApertureProperties(
            cellgrid, parameters, 50.0, None, category_filter, "basic", [50.0]
        )
    elif halo_type == "SO":
        return SOProperties(
            cellgrid, parameters, gas_filter, category_filter, "basic", 50.0, "physical"
        )


@pytest.mark.parametrize(
    "halo_type", ["Subhalo", "Aperture", "ProjectedAperture", "SO"]
)
def test_black_hole_position(halo_type):
    """
    When SOAP loads particles it wraps their coordinates to be near the halo
    centre, so they can be outside the box if the halo is close to the edge
    """
    dummy_halos = DummyHaloGenerator(912)
    calculator = build_calculator(halo_type, dummy_halos)

    # Generate a halo with a single black hole, and move it to the box edge
    input_halo, data, _, _, _, particle_numbers = dummy_halos.get_random_halo(1000)
    input_halo["is_central"] = 1
    boxsize = dummy_halos.get_cell_grid().boxsize
    new_centre = np.array([0.01, 99.99, 50.0]) * boxsize.units
    for ptype in data:
        data[ptype]["Coordinates"] += new_centre - input_halo["cofp"]
    input_halo["cofp"] = new_centre.to(input_halo["cofp"].units)
    data["PartType5"] = {name: arr[:1] for name, arr in data["PartType5"].items()}
    data["PartType5"]["GroupNr_bound"][:] = input_halo["index"]
    input_halo["nr_bound_part"] = sum(
        np.sum(data[ptype]["GroupNr_bound"] == input_halo["index"]) for ptype in data
    )
    position = np.array([-0.01, 100.01, 50.0]) * boxsize.units
    data["PartType5"]["Coordinates"][0] = position

    halo_result = dummy_halos.get_halo_result_template(particle_numbers)
    calculator.calculate(input_halo, 1 * unyt.Mpc, data, halo_result)
    group_name = calculator.group_name
    if halo_type == "ProjectedAperture":
        group_name += "/projx"
    result = halo_result[f"{group_name}/{PROPERTY_NAME}"][0]
    np.testing.assert_allclose(result.to_value(boxsize.units), [99.99, 0.01, 50])
