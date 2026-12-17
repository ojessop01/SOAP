"""Regression tests for aperture and projected aperture property fixes."""

import numpy as np
import unyt

from SOAP.particle_selection.SO_properties import SOParticleData
from SOAP.particle_selection.aperture_properties import (
    ApertureParticleData,
    ApertureProperties,
)
from SOAP.particle_selection.projected_aperture_properties import (
    ProjectedApertureProperties,
    SingleProjectionProjectedApertureParticleData,
)
from SOAP.particle_selection.subhalo_properties import SubhaloParticleData
from SOAP.property_table import PropertyTable


def _make_reg():
    reg = unyt.UnitRegistry()
    reg.add("snap_length", 1.0, unyt.dimensions.length)
    reg.add("snap_mass", 1.0, unyt.dimensions.mass)
    reg.add("a", 1.0, unyt.dimensions.dimensionless)
    return reg


def test_projected_aperture_dust_mass_flag_false():
    # B22: DustMass has no direct aperture-radius dependence and must be False
    assert ProjectedApertureProperties.property_names["DustMass"] is False


def test_projected_aperture_radius_9_kpc_no_float_roundtrip_value_error():
    # B23: 1000 * (0.001 * 9) == 9.000000000000002 != 9, causing ValueError in .index()
    reg = _make_reg()
    calc = object.__new__(ProjectedApertureProperties)
    calc.aperture_physical_radius_kpc = 9
    calc.physical_radius_mpc = 0.001 * 9
    calc.all_radii_kpc = [9, 30]
    calc.radii_filters = {9: "basic", 30: "basic"}
    calc.property_list = {}
    calc.property_filters = {}
    calc.category_filter = type(
        "CF",
        (),
        {"dmo": False, "get_do_calculation": lambda self, hr: {"basic": False}},
    )()
    calc.halo_filter = "basic"
    calc.strict_halo_copy = False
    calc.record_timings = False
    calc.group_name = "ProjectedAperture/9kpc"

    calc.calculate(
        {
            "cofp": unyt.unyt_array([0.0, 0.0, 0.0], units="snap_length", registry=reg),
            "index": 0,
        },
        search_radius=1.0 * unyt.Mpc,
        data={},
        halo_result={},
        shared_particle_data={},
    )


def test_projected_aperture_respects_halo_filter_when_copying():
    # B24: when do_calculation[self.halo_filter] is False, must write 0 instead of
    # copying non-zero values from the previous aperture.
    reg = _make_reg()
    calc = object.__new__(ProjectedApertureProperties)
    calc.aperture_physical_radius_kpc = 100
    calc.physical_radius_mpc = 0.1
    calc.all_radii_kpc = [50, 100]
    calc.radii_filters = {50: "basic", 100: "general"}
    calc.property_list = {"Mtot": PropertyTable.full_property_list["Mtot"]}
    calc.property_filters = {"TotalMass": "basic"}
    calc.category_filter = type(
        "CF",
        (),
        {
            "dmo": False,
            "get_do_calculation": lambda self, hr: {"basic": True, "general": False},
        },
    )()
    calc.halo_filter = "general"
    calc.strict_halo_copy = False
    calc.record_timings = False
    calc.group_name = "ProjectedAperture/100kpc"

    m50 = unyt.unyt_array(42.0, dtype=np.float32, units="snap_mass", registry=reg)
    halo_result = {
        "BoundSubhalo/EncloseRadius": (
            unyt.unyt_quantity(10.0, units="kpc", registry=reg),
            "",
            False,
            1,
        ),
        "ProjectedAperture/50kpc/projx/TotalMass": (m50, "", True, 0),
        "ProjectedAperture/50kpc/projy/TotalMass": (m50, "", True, 0),
        "ProjectedAperture/50kpc/projz/TotalMass": (m50, "", True, 0),
    }
    calc.calculate(
        {
            "cofp": unyt.unyt_array([0.0, 0.0, 0.0], units="snap_length", registry=reg),
            "index": 0,
        },
        search_radius=1.0 * unyt.Mpc,
        data={},
        halo_result=halo_result,
        shared_particle_data={},
    )
    assert (
        float(halo_result["ProjectedAperture/100kpc/projx/TotalMass"][0].value) == 0.0
    )


def test_aperture_does_not_copy_when_previous_halo_filter_failed():
    # B42: if the smaller aperture (50 kpc) failed its stricter halo_filter while
    # the larger aperture (100 kpc) passes, must not copy all-zero values from 50 kpc.
    reg = _make_reg()
    calc = object.__new__(ApertureProperties)
    calc.inclusive = False
    calc.aperture_physical_radius_kpc = 100
    calc.all_radii_kpc = [50, 100]
    calc.radii_filters = {50: "general", 100: "basic"}
    calc.property_list = {"Mtot": PropertyTable.full_property_list["Mtot"]}
    calc.property_filters = {"TotalMass": "basic"}
    calc.category_filter = type(
        "CF",
        (),
        {
            "dmo": False,
            "get_do_calculation": lambda self, hr: {"basic": True, "general": False},
        },
    )()
    calc.halo_filter = "basic"
    calc.strict_halo_copy = False
    calc.record_timings = False
    calc.group_name = "ExclusiveSphere/100kpc"

    called = {"compute": False}

    def _boom(*args, **kwargs):
        called["compute"] = True
        raise RuntimeError("entered compute branch as expected")

    calc.get_shared_particle_data = _boom

    m_zero = unyt.unyt_array(0.0, dtype=np.float32, units="snap_mass", registry=reg)
    halo_result = {
        "BoundSubhalo/EncloseRadius": (
            unyt.unyt_quantity(10.0, units="kpc", registry=reg),
            "",
            False,
            1,
        ),
        "ExclusiveSphere/50kpc/TotalMass": (m_zero, "", True, 0),
    }
    try:
        calc.calculate(
            {
                "cofp": unyt.unyt_array(
                    [0.0, 0.0, 0.0], units="snap_length", registry=reg
                ),
                "index": 0,
            },
            search_radius=1.0 * unyt.Mpc,
            data={},
            halo_result=halo_result,
            shared_particle_data={},
        )
    except RuntimeError as e:
        assert "entered compute branch" in str(e)
    assert called["compute"] is True


def test_inclusive_ex_situ_fraction_compares_against_self_index():
    # B25: in InclusiveSphere, a star bound to neighbour halo 99 that formed in 99
    # has group_nr == birth_group_nr (99 == 99) but is ex-situ to halo 10!
    obj = object.__new__(ApertureParticleData)
    obj.__dict__["_lazy_Nstar"] = 2
    obj.index = 10
    obj.__dict__["_lazy_star_mask_all"] = np.array([True, True])
    obj.__dict__["_lazy_star_mask_ap"] = np.array([True, True])
    obj.__dict__["_lazy_star_mass_fraction"] = unyt.unyt_array(
        [0.5, 0.5], units="dimensionless"
    )
    dsets = {
        "PartType4/GroupNr_bound": np.array([10, 99]),
        "PartType4/BirthHaloCatalogueIndex": np.array([10, 99]),
    }
    obj.get_dataset = lambda name: dsets[name]
    np.testing.assert_allclose(float(obj.ExSituFraction.value), 0.5, rtol=1e-12)


def test_bhmaxpos_wrapped_modulo_boxsize_in_all_calculators():
    # B43: unwrapped negative BH coordinate across periodic boundary must wrap into [0, boxsize)
    pos = unyt.unyt_array([[-0.5, 50.0, 100.5]], units="Mpc")
    box = 100.0 * unyt.Mpc

    for cls, sel_attr in (
        (SOParticleData, "bh_selection"),
        (ApertureParticleData, "bh_mask_ap"),
        (SubhaloParticleData, "bh_mask_all"),
    ):
        obj = object.__new__(cls)
        obj.__dict__["_lazy_Nbh"] = 1
        obj.__dict__["_lazy_iBHmax"] = 0
        obj.boxsize = box
        obj.__dict__["_lazy_bh_mask_all"] = np.array([True])
        obj.__dict__[f"_lazy_{sel_attr}"] = np.array([True])
        obj.__dict__["bh_selection"] = np.array([True])
        obj.get_dataset = lambda name: pos
        res = obj.BHmaxpos
        np.testing.assert_allclose(res.to_value("Mpc"), [99.5, 50.0, 0.5], rtol=1e-12)

    # Projected aperture
    pobj = object.__new__(SingleProjectionProjectedApertureParticleData)
    pobj.__dict__["_lazy_Nbh"] = 1
    pobj.__dict__["_lazy_iBHmax"] = 0
    pobj.__dict__["_lazy_bh_mask_all"] = np.array([True])
    pobj.__dict__["_lazy_bh_mask_ap"] = np.array([True])
    pobj.part_props = type(
        "P", (), {"boxsize": box, "get_dataset": lambda self, n: pos}
    )()
    np.testing.assert_allclose(
        pobj.BHmaxpos.to_value("Mpc"), [99.5, 50.0, 0.5], rtol=1e-12
    )


def test_projected_aperture_dust_mass_fraction_floor():
    # B44: dust mass fractions < 1e-10 must be zeroed out in ProjectedAperture
    pobj = object.__new__(SingleProjectionProjectedApertureParticleData)
    pobj.__dict__["_lazy_Ngas"] = 2
    pobj.__dict__["_lazy_gas_mask_all"] = np.array([True, True])
    pobj.__dict__["_lazy_gas_mask_ap"] = np.array([True, True])
    raw = unyt.unyt_array([1e-12, 1e-4], units="dimensionless")
    pobj.part_props = type("P", (), {"get_dataset": lambda self, n: raw.copy()})()
    res = pobj.gas_total_dust_mass_fractions
    assert float(res[0].value) == 0.0
    np.testing.assert_allclose(float(res[1].value), 1e-4, rtol=1e-12)
