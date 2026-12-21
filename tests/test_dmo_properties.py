"""
Check which properties are calculated for dark matter only runs
"""

import unyt

from SOAP.core.category_filter import CategoryFilter
from SOAP.core.parameter_file import ParameterFile
from SOAP.particle_selection.SO_properties import SOProperties
from SOAP.property_table import PropertyTable

from dummy_halo_generator import DummyHaloGenerator


def test_baryonic_properties_are_not_dmo_properties():
    """
    Properties which only use baryonic particles can't be calculated in a DMO run
    """
    baryon_types = {"PartType0", "PartType4", "PartType5"}
    for prop in PropertyTable.full_property_list.values():
        ptypes = {dataset.split("/")[0] for dataset in prop.particle_properties}
        if len(ptypes) and ptypes <= baryon_types:
            assert not prop.dmo_property, prop.name


def test_neutrino_properties_in_dmo_run():
    """
    DMO runs can contain neutrino particles, so check that all the neutrino
    properties are calculated
    """
    dummy_halos = DummyHaloGenerator(3215)
    dummy_halos.get_cell_grid().snapshot_datasets.setup_aliases({})
    category_filter = CategoryFilter(dummy_halos.get_filters({}), dmo=True)
    so_properties = SOProperties(
        dummy_halos.get_cell_grid(),
        ParameterFile(parameter_dictionary={}),
        dummy_halos.get_recently_heated_gas_filter(),
        category_filter,
        "basic",
        50.0,
        "physical",
    )

    input_halo, data, _, _, _, particle_numbers = dummy_halos.get_random_halo(
        1000, has_neutrinos=True
    )
    input_halo["is_central"] = 1
    data = {ptype: data[ptype] for ptype in ["PartType1", "PartType6"]}
    halo_result = dummy_halos.get_halo_result_template(particle_numbers)
    so_properties.calculate(input_halo, 1 * unyt.Mpc, data, halo_result)

    for name in [
        "NumberOfNeutrinoParticles",
        "RawNeutrinoMass",
        "NoiseSuppressedNeutrinoMass",
    ]:
        assert halo_result[f"SO/50_kpc/{name}"][0] > 0
