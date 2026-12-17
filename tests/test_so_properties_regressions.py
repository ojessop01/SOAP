"""Regression tests for SO_properties.py and shared_halo_particle_data.py fixes."""

import numpy as np
import pytest
import unyt

from SOAP.catalogue_readers.read_swift_fof import DEFAULT_NULL_FOF_ID
from SOAP.particle_selection.SO_properties import (
    SOParticleData,
    SOProperties,
    find_SO_radius_and_mass,
)
from SOAP.particle_selection.halo_properties import SearchRadiusTooSmallError
from SOAP.particle_selection.shared_halo_particle_data import SharedHaloParticleData


class _MinimalShared:
    """Minimal SharedHaloParticleData stub for compute_SO_radius_and_mass tests."""

    def __init__(
        self, ordered_radius, cumulative_mass, density, mass=None, radius=None
    ):
        self.ordered_radius = ordered_radius
        self.cumulative_mass = cumulative_mass
        self.density = density
        self.nr_parts = len(ordered_radius)
        self.mass = mass if mass is not None else unyt.unyt_array([1.0], units="Msun")
        self.radius = (
            radius if radius is not None else unyt.unyt_array([0.0], units="Mpc")
        )
        self.position = unyt.unyt_array(np.zeros((len(self.mass), 3)), units="Mpc")
        self.velocity = unyt.unyt_array(np.zeros((len(self.mass), 3)), units="km/s")
        self.types = np.ones(len(self.mass), dtype=np.int32)
        self.softening = unyt.unyt_array(np.ones(len(self.mass)), units="Mpc")
        self.is_bound_to_satellite = np.zeros(len(self.mass), dtype=bool)
        self.is_bound_to_external = np.zeros(len(self.mass), dtype=bool)
        self.has_neutrinos = False
        self.data = {}
        self.snapshot_datasets = None
        self.centre = unyt.unyt_array([0.0, 0.0, 0.0], units="Mpc")
        self.index = 0
        self.input_halo = {"index": 0, "cofp": self.centre}
        self.types_present = ["PartType1"]
        self.softening_of_parttype = {"PartType1": 0.01 * unyt.Mpc}

    def compute_mass_profile(self, cosmology):
        return


def _make_so_data(shared, search_radius=10.0 * unyt.Mpc, cosmology=None):
    cosmo = cosmology or {
        "nu_density": 0.0 * unyt.Msun / unyt.Mpc**3,
        "H": 70.0 * unyt.km / unyt.s / unyt.Mpc,
        "pseudo_evolution_coeff": 0.0,
    }
    return SOParticleData(
        shared,
        recently_heated_gas_filter=None,
        observer_position=unyt.unyt_array([0.0, 0.0, 0.0], units="Mpc"),
        core_excision_fraction=0.0,
        virial_definition="200_crit",
        compute_flow_rates=True,
        search_radius=search_radius,
        cosmology=cosmo,
        boxsize=100.0 * unyt.Mpc,
    )


def test_compute_so_radius_and_mass_initialises_defaults_when_empty():
    # B2: nr_parts == 0 or (reference_density == 0 and physical_radius == 0)
    # previously raised AttributeError on self.SO_r / self.SO_mass.
    empty_r = unyt.unyt_array([], units="Mpc")
    empty_m = unyt.unyt_array([], units="Msun")
    empty_rho = unyt.unyt_array([], units="Msun / Mpc**3")
    shared = _MinimalShared(empty_r, empty_m, empty_rho)

    # Case 1: reference_density > 0 with nr_parts == 0
    so1 = _make_so_data(shared)
    assert not so1.compute_SO_radius_and_mass(
        1e10 * unyt.Msun / unyt.Mpc**3, 0.0 * unyt.Mpc
    )

    # Case 2: physical_radius > 0 with nr_parts == 0
    so2 = _make_so_data(shared)
    assert not so2.compute_SO_radius_and_mass(
        0.0 * unyt.Msun / unyt.Mpc**3, 0.05 * unyt.Mpc
    )

    # Case 3: reference_density == 0 and physical_radius == 0
    so3 = _make_so_data(shared)
    assert not so3.compute_SO_radius_and_mass(
        0.0 * unyt.Msun / unyt.Mpc**3, 0.0 * unyt.Mpc
    )


def test_physical_so_i_zero_interpolates_from_origin():
    # B18: when ordered_radius[0] > physical_radius, master returned cumulative_mass[0]
    # (100 Msun at 2 Mpc) instead of linearly interpolating to 0.05 Mpc (2.5 Msun).
    r = unyt.unyt_array([2.0], units="Mpc")
    m = unyt.unyt_array([100.0], units="Msun")
    rho = m / (4.0 / 3.0 * np.pi * r**3)
    shared = _MinimalShared(r, m, rho)
    so = _make_so_data(shared)
    assert so.compute_SO_radius_and_mass(0.0 * unyt.Msun / unyt.Mpc**3, 0.05 * unyt.Mpc)
    np.testing.assert_allclose(so.SO_mass.to_value("Msun"), 2.5, rtol=1e-12)


def test_physical_so_raises_when_larger_than_search_radius():
    # B19: SOProperties.calculate for physical SO must raise SearchRadiusTooSmallError
    # when physical_radius > search_radius.
    r = unyt.unyt_array([0.01, 0.02], units="Mpc")
    m = unyt.unyt_array([10.0, 20.0], units="Msun")
    rho = m / (4.0 / 3.0 * np.pi * r**3)
    shared = _MinimalShared(r, m, rho)

    calc = object.__new__(SOProperties)
    calc.property_list = {}
    calc.property_filters = {}
    calc.category_filter = type(
        "CF", (), {"dmo": False, "get_do_calculation": lambda self, hr: {"basic": True}}
    )()
    calc.halo_filter = "basic"
    calc.get_shared_particle_data = lambda ih, d, spd: shared
    calc.filter = None
    calc.observer_position = unyt.unyt_array([0.0, 0.0, 0.0], units="Mpc")
    calc.core_excision_fraction = 0.0
    calc.virial_definition = False
    calc.compute_flow_rates = False
    calc.cosmology = {"nu_density": 0.0 * unyt.Msun / unyt.Mpc**3}
    calc.boxsize = 100.0 * unyt.Mpc
    calc.physical_radius_mpc = 0.05
    calc.reference_density = 0.0 * unyt.Msun / unyt.Mpc**3
    calc.group_name = "SO/50_kpc"
    calc.label = "50_kpc"
    calc.core_excision_string = ""
    calc.record_timings = False

    reg = unyt.UnitRegistry()
    input_halo = {
        "cofp": unyt.unyt_array([0.0, 0.0, 0.0], units="Mpc", registry=reg),
        "is_central": 1,
        "index": 0,
    }
    with pytest.raises(SearchRadiusTooSmallError):
        calc.calculate(
            input_halo,
            search_radius=unyt.unyt_quantity(0.02, units="Mpc", registry=reg),
            data={},
            halo_result={},
            shared_particle_data={},
        )


def test_mnu_ns_returns_background_when_nnu_is_zero():
    # B20: MnuNS must return nu_density * SO_volume when Nnu == 0 and nu_density > 0
    obj = object.__new__(SOParticleData)
    obj.__dict__["_lazy_Nnu"] = 0
    obj.cosmology = {"nu_density": 1e9 * unyt.Msun / unyt.Mpc**3}
    obj.SO_volume = 2.0 * unyt.Mpc**3
    res = obj.MnuNS
    assert res is not None
    np.testing.assert_allclose(res.to_value("Msun"), 2e9, rtol=1e-12)


def test_find_so_radius_r1_equals_r2_crossing():
    # B21: two particles at the exact same radius where density drops across threshold
    # (e.g. negative-weight neutrino) previously ran off the end of density and raised.
    r = unyt.unyt_array([0.5, 1.0, 1.0, 2.0], units="Mpc")
    m = unyt.unyt_array([10.0, 10.0, 2.0, 2.1], units="Msun")
    rho = m / (4.0 / 3.0 * np.pi * r**3)
    ref_rho = 1.0 * unyt.Msun / unyt.Mpc**3  # between rho[1] (~2.39) and rho[2] (~0.48)
    so_r, so_m, so_v = find_SO_radius_and_mass(r, rho, m, ref_rho)
    np.testing.assert_allclose(so_r.to_value("Mpc"), 1.0, rtol=1e-12)


def test_concentration_from_r1_nonpositive_is_finite():
    # B38: R1 <= 0 previously produced NaN in concentration_from_R1
    for val in (0.0, -0.5):
        c = SOParticleData.concentration_from_R1(val * unyt.dimensionless)
        assert np.isfinite(float(c.value))
        assert float(c.value) == 1000.0


def test_shared_nu_softening_units_and_all_zero_radii():
    # B39 & B40: nu_softening must have length units (not length**2), and all-r==0
    # particles must yield nr_parts == 0 without dividing by zero.
    class _FakeSnapDsets:
        def get_dataset(self, name, data_dict):
            pt, dset = name.split("/")
            return data_dict[pt][dset]

    data = {
        "PartType1": {
            "Coordinates": unyt.unyt_array(
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], units="Mpc"
            ),
            "Masses": unyt.unyt_array([1.0, 1.0], units="Msun"),
            "Velocities": unyt.unyt_array(np.zeros((2, 3)), units="km/s"),
            "GroupNr_bound": unyt.unyt_array([0, 0], units="dimensionless"),
            "FOFGroupIDs": unyt.unyt_array([1, 1], units="dimensionless"),
        },
        "PartType6": {
            "Coordinates": unyt.unyt_array([[0.0, 0.0, 0.0]], units="Mpc"),
            "Masses": unyt.unyt_array([0.1], units="Msun"),
            "Weights": unyt.unyt_array([1.0], units="dimensionless"),
        },
    }
    soft = {"PartType1": 0.01 * unyt.Mpc, "PartType6": 0.01 * unyt.Mpc}
    shared = SharedHaloParticleData(
        input_halo={"cofp": unyt.unyt_array([0.0, 0.0, 0.0], units="Mpc"), "index": 0},
        data=data,
        snapshot_datasets=_FakeSnapDsets(),
        types_present=["PartType1"],
        softening_of_parttype=soft,
        inclusive=True,
    )
    with np.errstate(divide="raise", invalid="raise"):
        shared.compute_mass_profile({"nu_density": 0.0 * unyt.Msun / unyt.Mpc**3})
    assert shared.nu_softening.units.dimensions == unyt.dimensions.length
    assert shared.nr_parts == 0


def test_compute_bound_masks_excludes_null_fof_id():
    # B41: hostless central (fofid == DEFAULT_NULL_FOF_ID) must not classify another
    # hostless subhalo (also DEFAULT_NULL_FOF_ID) as a same-FOF satellite.
    class _FakeSnapDsets:
        def get_dataset(self, name, data_dict):
            pt, dset = name.split("/")
            return data_dict[pt][dset]

    data = {
        "PartType1": {
            "Coordinates": unyt.unyt_array(
                [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], units="Mpc"
            ),
            "Masses": unyt.unyt_array([1.0, 1.0], units="Msun"),
            "Velocities": unyt.unyt_array(np.zeros((2, 3)), units="km/s"),
            "GroupNr_bound": unyt.unyt_array([0, 99], units="dimensionless"),
            "FOFGroupIDs": unyt.unyt_array(
                [DEFAULT_NULL_FOF_ID, DEFAULT_NULL_FOF_ID], units="dimensionless"
            ),
        }
    }
    shared = SharedHaloParticleData(
        input_halo={"cofp": unyt.unyt_array([0.0, 0.0, 0.0], units="Mpc"), "index": 0},
        data=data,
        snapshot_datasets=_FakeSnapDsets(),
        types_present=["PartType1"],
        softening_of_parttype={"PartType1": 0.01 * unyt.Mpc},
        inclusive=True,
    )
    shared.compute_bound_masks(DEFAULT_NULL_FOF_ID)
    assert shared.is_bound_to_satellite[1] == False
    assert shared.is_bound_to_external[1] == True


def test_flow_rate_computes_outer_shell_when_zero_particles_inside_so_r():
    # B53: when Ngas == 0 inside R_SO but gas lies in [R_SO, 1.05 * R_SO],
    # ColdGasMassFlowRate must still compute the outer-shell flow rate.
    class _FakeSnapDsets:
        def get_dataset(self, name, data_dict):
            pt, dset = name.split("/")
            return data_dict[pt][dset]

    data = {
        "PartType0": {
            "Coordinates": unyt.unyt_array([[1.02, 0.0, 0.0]], units="Mpc"),
            "Masses": unyt.unyt_array([10.0], units="Msun"),
            "Velocities": unyt.unyt_array([[-100.0, 0.0, 0.0]], units="km/s"),
            "Temperatures": unyt.unyt_array([500.0], units="K"),
        }
    }
    obj = object.__new__(SOParticleData)
    obj.data = data
    obj.snapshot_datasets = _FakeSnapDsets()
    obj.centre = unyt.unyt_array([0.0, 0.0, 0.0], units="Mpc")
    obj.SO_r = 1.0 * unyt.Mpc
    obj.search_radius = 2.0 * unyt.Mpc
    obj.compute_flow_rates = True
    obj.cosmology = {
        "H": 70.0 * unyt.km / unyt.s / unyt.Mpc,
        "pseudo_evolution_coeff": 0.0,
    }
    obj.__dict__["_lazy_Ngas"] = 0
    obj.__dict__["_lazy_vcom"] = unyt.unyt_array([0.0, 0.0, 0.0], units="km/s")
    obj.__dict__["_lazy_vcom_ten_percent"] = unyt.unyt_array(
        [0.0, 0.0, 0.0], units="km/s"
    )
    obj.__dict__["_lazy_vcom_thirty_percent"] = unyt.unyt_array(
        [0.0, 0.0, 0.0], units="km/s"
    )
    obj.__dict__["_lazy_Vmax_soft"] = 100.0 * unyt.km / unyt.s

    fr = obj.ColdGasMassFlowRate
    assert fr is not None
    assert float(fr[2].value) > 0.0  # inflow at R_SO shell
