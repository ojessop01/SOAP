"""Regression tests for inertia_tensors.py bug fixes (B1, B11, B12)."""

import numpy as np
import pytest
import unyt

from SOAP.particle_selection.halo_properties import SearchRadiusTooSmallError
from SOAP.property_calculation.inertia_tensors import (
    get_weighted_inertia_tensor,
    get_weighted_projected_inertia_tensor,
)


def test_reduced_inertia_tensor_unit_independent_inner_100pc():
    # B1: master ran np.isclose(r**2, 0) in Mpc**2 before .to("kpc"), dropping all
    # particles within 100 pc (sqrt(1e-8) Mpc) and returning None for inner-50pc stars.
    rng = np.random.default_rng(0)
    pos_kpc = unyt.unyt_array(rng.normal(0.0, 0.05, size=(50, 3)), units="kpc")
    pos_mpc = pos_kpc.to("Mpc")
    weights = unyt.unyt_array(np.ones(50), units="Msun")
    rad = unyt.unyt_quantity(10.0, units="kpc")

    res_3d_kpc = get_weighted_inertia_tensor(
        weights, pos_kpc, rad, reduced=True, max_iterations=1
    )
    res_3d_mpc = get_weighted_inertia_tensor(
        weights, pos_mpc, rad, reduced=True, max_iterations=1
    )
    assert res_3d_kpc is not None and res_3d_mpc is not None
    np.testing.assert_allclose(res_3d_mpc.value, res_3d_kpc.value, rtol=1e-12)

    res_2d_kpc = get_weighted_projected_inertia_tensor(
        weights, pos_kpc, axis=2, radius=rad, reduced=True, max_iterations=1
    )
    res_2d_mpc = get_weighted_projected_inertia_tensor(
        weights, pos_mpc, axis=2, radius=rad, reduced=True, max_iterations=1
    )
    assert res_2d_kpc is not None and res_2d_mpc is not None
    np.testing.assert_allclose(res_2d_mpc.value, res_2d_kpc.value, rtol=1e-12)


def test_iterative_inertia_checks_ellipsoid_semimajor_axis_against_search_radius():
    # B11: elongated distribution has R < search_radius < max(axis);
    # master checked np.max(R) > search_radius and missed the truncation.
    rng = np.random.default_rng(42)
    pos = np.column_stack(
        [
            rng.uniform(-40.0, 40.0, 200),
            rng.uniform(-2.0, 2.0, 200),
            rng.uniform(-2.0, 2.0, 200),
        ]
    )
    pos = unyt.unyt_array(pos, units="kpc")
    w = unyt.unyt_array(np.ones(200), units="Msun")
    R = unyt.unyt_quantity(30.0, units="kpc")
    search_r = unyt.unyt_quantity(35.0, units="kpc")

    with pytest.raises(SearchRadiusTooSmallError):
        get_weighted_inertia_tensor(
            w, pos, R, search_radius=search_r, max_iterations=20
        )


def test_inertia_zero_weights_and_coplanar_eigenvalues_no_divzero():
    # B12: zero weight sum or coplanar particles (zero smallest eigenvalue) must not
    # raise FloatingPointError under strict np.errstate.
    rng = np.random.default_rng(7)
    pos = unyt.unyt_array(rng.normal(0.0, 5.0, size=(40, 3)), units="kpc")
    zero_w = unyt.unyt_array(np.zeros(40), units="Msun")
    R = unyt.unyt_quantity(50.0, units="kpc")

    with np.errstate(divide="raise", invalid="raise"):
        assert get_weighted_inertia_tensor(zero_w, pos, R) is None
        assert get_weighted_projected_inertia_tensor(zero_w, pos, 2, R) is None

    # Coplanar particles (z == 0) have eig_val[0] == 0
    pos_planar = pos.copy()
    pos_planar[:, 2] = 0.0 * unyt.kpc
    ones_w = unyt.unyt_array(np.ones(40), units="Msun")
    with np.errstate(divide="raise", invalid="raise"):
        res = get_weighted_inertia_tensor(ones_w, pos_planar, R, max_iterations=20)
    assert res is not None and np.all(np.isfinite(res.value))
