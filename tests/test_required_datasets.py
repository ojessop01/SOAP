import pytest

from SOAP.core.parameter_file import ParameterFile


@pytest.mark.parametrize(
    "property_name, datasets",
    [
        ("XRayPhotonLuminosityCoreExcision", ["XrayPhotonLuminosities"]),
        (
            "XRayPhotonLuminosityInRestframeCoreExcision",
            ["XrayPhotonLuminositiesRestframe"],
        ),
        (
            "SpectroscopicLikeTemperatureCoreExcision",
            ["Densities", "Masses", "Temperatures"],
        ),
    ],
)
def test_core_excision_datasets(property_name, datasets):
    """
    SOAP aborts if a property is enabled in the parameter file, but a dataset
    listed in the property table is missing from the snapshot. So the
    properties should only list the datasets they use.
    """
    parameter_file = ParameterFile(
        parameter_dictionary={"SOProperties": {"properties": {property_name: True}}}
    )
    parameter_file.set_available_datasets({"PartType0": {"Coordinates", *datasets}})
    parameter_file.get_property_filters("SOProperties", [property_name])
    assert parameter_file.uncomputable_properties == {}
