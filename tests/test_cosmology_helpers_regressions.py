"""Regression tests for RecentlyHeatedGasFilter and StellarAgeCalculator fixes."""

import astropy.units as u
from astropy.cosmology import w0waCDM
import numpy as np
import unyt

from SOAP.particle_filter.recently_heated_gas_filter import RecentlyHeatedGasFilter
from SOAP.property_calculation.stellar_age_calculator import StellarAgeCalculator


def _make_cellgrid(z_now=0.0):
    reg = unyt.UnitRegistry()
    reg.add("snap_time", 1.0, unyt.dimensions.time)
    H0_s = (68.1 * u.km / u.s / u.Mpc).to(1 / u.s).value
    cosmo_ref = w0waCDM(
        H0=68.1, Om0=0.306, Ode0=0.694, w0=-1.0, wa=0.0, Tcmb0=2.7255, Ob0=0.0486
    )
    cosmo_dict = {
        "H0 [internal units]": H0_s,
        "Omega_b": 0.0486,
        "Omega_lambda": 0.694,
        "Omega_m": 0.306,
        "Omega_g": float(cosmo_ref.Ogamma0),
        "Omega_r": float(cosmo_ref.Ogamma0 + cosmo_ref.Onu0),
        "w_0": -1.0,
        "w_a": 0.0,
        "Redshift": z_now,
    }
    return type(
        "CellGrid",
        (),
        {
            "cosmology": cosmo_dict,
            "snap_unit_registry": reg,
            "AGN_delta_T": 1e8 * unyt.K,
        },
    )()


def test_recently_heated_filter_high_redshift_young_universe():
    # B17: at z=30 (universe age ~100 Myr) with delta_time=150 Myr, master crashed
    # inside astropy's z_at_value with CosmologyError instead of setting a_limit = 0.
    cg = _make_cellgrid(z_now=30.0)
    filt = RecentlyHeatedGasFilter(
        cg, delta_time=150.0 * unyt.Myr, use_AGN_delta_T=False, initialised=True
    )
    assert float(filt.a_limit.value) == 0.0


def test_recently_heated_filter_metadata_values_are_scalars():
    # B52: trailing commas previously wrapped 5 metadata values in 1-element tuples
    cg = _make_cellgrid(z_now=0.0)
    filt = RecentlyHeatedGasFilter(
        cg, delta_time=15.0 * unyt.Myr, use_AGN_delta_T=True, initialised=True
    )
    meta = filt.get_metadata()
    for key in (
        "AGN_delta_T_in_K",
        "delta_logT_min",
        "delta_logT_max",
        "Tmin_in_K",
        "Tmax_in_K",
    ):
        assert not isinstance(meta[key], tuple)


def test_stellar_age_calculator_uses_omega_g_not_omega_r():
    # B36: using Omega_r instead of Omega_g double-counted relativistic neutrinos in
    # astropy's w0waCDM, shifting high-z lookback times (and crashing if Omega_r omitted).
    cg = _make_cellgrid(z_now=0.0)
    calc = StellarAgeCalculator(cg)
    cosmo_ref = w0waCDM(
        H0=68.1, Om0=0.306, Ode0=0.694, w0=-1.0, wa=0.0, Tcmb0=2.7255, Ob0=0.0486
    )
    # Compare lookback time at z=49 (a = 1/50), where radiation density difference is visible
    expected_myr = cosmo_ref.lookback_time(49.0).to_value(u.Myr)
    actual_myr = float(calc.age_lookup[0].to_value("Myr"))
    np.testing.assert_allclose(actual_myr, expected_myr, rtol=1e-4)
