import pytest
import unyt

from SOAP.core.category_filter import CategoryFilter
from SOAP.core.parameter_file import ParameterFile
from SOAP.particle_selection.projected_aperture_properties import (
    ProjectedApertureProperties,
)

from dummy_halo_generator import DummyHaloGenerator


@pytest.mark.parametrize("radius_kpc", [9, 13.0, 30.0, 51, 100.0])
def test_aperture_radius(radius_kpc):
    """
    Check we can use any value for the aperture radius, including those which
    are not recovered when converting from kpc to Mpc and back
    """
    dummy_halos = DummyHaloGenerator(4521)
    dummy_halos.get_cell_grid().snapshot_datasets.setup_aliases({})
    parameters = ParameterFile(
        parameter_dictionary={
            "ProjectedApertureProperties": {"properties": {"TotalMass": True}},
            "calculations": {"calculate_missing_properties": False},
        }
    )
    aperture = ProjectedApertureProperties(
        dummy_halos.get_cell_grid(),
        parameters,
        radius_kpc,
        None,
        CategoryFilter({}),
        "basic",
        [0.1, radius_kpc],
    )
    input_halo, data, _, _, _, particle_numbers = dummy_halos.get_random_halo(100)
    halo_result = dummy_halos.get_halo_result_template(particle_numbers)
    aperture.calculate(input_halo, 1 * unyt.Mpc, data, halo_result)
    assert halo_result[f"{aperture.group_name}/projx/TotalMass"][0] > 0
