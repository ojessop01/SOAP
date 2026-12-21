import numpy as np
import unyt

from dummy_halo_generator import DummyHaloGenerator
from SOAP.property_calculation.half_mass_radius import (
    get_half_mass_radius,
    get_half_light_radius,
)
from SOAP.property_calculation.kinematic_properties import (
    get_angular_momentum_and_kappa_corot_luminosity_weighted,
    get_vmax,
)
from SOAP.property_calculation.stellar_age_calculator import StellarAgeCalculator


def test_kappa_corot_half_light_and_vmax():
    dummy = DummyHaloGenerator(101)
    reg = dummy.unit_registry
    rng = np.random.default_rng(7)
    N = 300
    pos = unyt.unyt_array(rng.normal(0.0, 20.0, size=(N, 3)), units="kpc", registry=reg)
    vel = unyt.unyt_array(rng.normal(0.0, 120.0, size=(N, 3)), units="km/s", registry=reg)
    mass = unyt.unyt_array(rng.uniform(0.5, 2.0, size=N), units="Msun", registry=reg)
    lum = unyt.unyt_array(rng.uniform(0.1, 10.0, size=(N, 9)), units="dimensionless", registry=reg)
    vref = unyt.unyt_array(np.array([5.0, -3.0, 2.0]), units="km/s", registry=reg)

    Ltot, kappa, M_cr, L_cr = get_angular_momentum_and_kappa_corot_luminosity_weighted(
        mass,
        pos,
        vel,
        lum,
        reference_velocity=vref,
        do_counterrot_mass=True,
        do_counterrot_luminosity=True,
    )
    assert Ltot.shape == (27,)
    assert kappa.shape == (9,)
    assert np.all((kappa.value >= 0.0) & (kappa.value <= 1.0))
    assert np.all((M_cr.value >= 0.0) & (M_cr.value <= mass.sum().value))

    r = unyt.unyt_array(np.linalg.norm(pos.value, axis=1), units="kpc", registry=reg)
    hl9 = get_half_light_radius(r, lum, lum.sum(axis=0))
    for b in range(9):
        hb = get_half_mass_radius(r, lum[:, b], lum[:, b].sum())
        np.testing.assert_allclose(hl9.value[b], hb.value, rtol=1e-12)

    rv1, vm1 = get_vmax(mass, r)
    rv2, vm2 = get_vmax(mass, r, isort=np.argsort(r.value))
    np.testing.assert_allclose(rv1.value, rv2.value, rtol=1e-14)
    np.testing.assert_allclose(vm1.value, vm2.value, rtol=1e-14)


def test_stellar_age_and_gas_filters():
    dummy = DummyHaloGenerator(202)
    cellgrid = dummy.get_cell_grid()
    sac = StellarAgeCalculator(cellgrid)
    a_vals = unyt.unyt_array(
        np.array([0.001, 0.02, 0.25, 0.5, 0.99, 1.0, 1.5]),
        units="dimensionless",
        registry=dummy.unit_registry,
    )
    ages = sac.stellar_age(a_vals)
    ref = np.interp(a_vals.value, sac.a_lookup, sac.age_lookup.value)
    np.testing.assert_allclose(ages.value, ref, rtol=1e-12, atol=1e-12)

    cdf = dummy.get_cold_dense_gas_filter()
    rng = np.random.default_rng(9)
    T = unyt.unyt_array(rng.lognormal(10.0, 2.0, 200), units="K", registry=dummy.unit_registry)
    rho = unyt.unyt_array(rng.lognormal(-25.0, 3.0, 200), units="g/cm**3", registry=dummy.unit_registry)
    m = cdf.is_cold_and_dense(T, rho)
    m_ref = (T < cdf.maximum_temperature) & (rho / unyt.mh > cdf.minimum_hydrogen_number_density)
    assert np.array_equal(m, m_ref)
