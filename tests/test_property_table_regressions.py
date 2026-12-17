"""Regression tests for SOAP/property_table.py metadata fixes."""

from SOAP.property_table import PropertyTable


def test_ex_situ_fraction_not_dmo():
    # B25: ExSituFraction uses PartType4 (stars) and must not be flagged as DMO
    assert PropertyTable.full_property_list["ExSituFraction"].dmo_property is False


def test_doppler_b_stored_as_physical():
    # B45: DopplerB is a physical dimensionless quantity (not comoving with a^1)
    prop = PropertyTable.full_property_list["DopplerB"]
    assert prop.output_physical is True
    assert prop.a_scale_exponent == 0


def test_nnu_and_projected_total_inertia_tensors_are_dmo():
    # B45: Nnu and ProjectedTotalInertiaTensor* apply to DMO runs
    props = PropertyTable.full_property_list
    assert props["Nnu"].dmo_property is True
    for key in (
        "ProjectedTotalInertiaTensor",
        "ProjectedTotalInertiaTensorReduced",
        "ProjectedTotalInertiaTensorNoniterative",
        "ProjectedTotalInertiaTensorReducedNoniterative",
    ):
        assert props[key].dmo_property is True


def test_core_excised_particle_properties_have_no_unused_or_duplicate_entries():
    # B54: remove unused and duplicated particle_properties entries
    props = PropertyTable.full_property_list
    assert (
        "PartType0/Temperatures"
        not in props["Xrayphlum_core_excision"].particle_properties
    )
    assert (
        "PartType0/ElementMassFractions"
        not in props["Xrayphlum_restframe_core_excision"].particle_properties
    )
    assert (
        "PartType0/LastAGNFeedbackScaleFactors"
        not in props["SpectroscopicLikeTemperature_core_excision"].particle_properties
    )
    no_agn_dsets = props[
        "SpectroscopicLikeTemperature_no_agn_core_excision"
    ].particle_properties
    assert no_agn_dsets.count("PartType0/LastAGNFeedbackScaleFactors") == 1


def test_kinetic_energy_descriptions_reference_total_vcom():
    # B54: KineticEnergyGas/Stars are computed relative to total vcom, not gas/star vcom
    props = PropertyTable.full_property_list
    assert "gas centre of mass velocity" not in props["KineticEnergyGas"].description
    assert (
        "stellar centre of mass velocity" not in props["KineticEnergyStars"].description
    )
