"""Regression tests for kinematics zero-L and zero-luminosity edge cases."""

import numpy as np
import unyt

from SOAP.particle_selection.SO_properties import SOParticleData
from SOAP.particle_selection.aperture_properties import ApertureParticleData
from SOAP.particle_selection.subhalo_properties import SubhaloParticleData
from SOAP.property_calculation.cylindrical_coordinates import build_rotation_matrix
from SOAP.property_calculation.kinematic_properties import (
    get_angular_momentum_and_kappa_corot_luminosity_weighted,
    get_angular_momentum_and_kappa_corot_weighted,
    get_cylindrical_velocity_dispersion_vector_luminosity_weighted,
    get_rotation_velocity_luminosity_weighted,
)


def _make_stub_part_data(cls, **attrs):
    """Instantiate a ParticleData subclass bypassing __init__ for targeted property tests."""
    obj = object.__new__(cls)
    for k, v in attrs.items():
        obj.__dict__[k] = v
        obj.__dict__[f"_lazy_{k}"] = v
    return obj


def test_build_rotation_matrix_antiparallel_x():
    # B13: z_target = [-1, 0, 0] previously crossed [1, 0, 0] -> zero norm -> NaN / FloatingPointError
    with np.errstate(divide="raise", invalid="raise"):
        R = build_rotation_matrix(np.array([-1.0, 0.0, 0.0]))
    assert np.all(np.isfinite(R))
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(R[2], [-1.0, 0.0, 0.0], atol=1e-12)


def test_zero_luminosity_band_kinematics_no_divzero():
    # B16: a zero-luminosity band must not divide by zero under strict np.errstate
    pos = unyt.unyt_array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], units="kpc")
    vel = unyt.unyt_array([[0.0, 10.0, 0.0], [0.0, -10.0, 0.0]], units="km/s")
    mass = unyt.unyt_array([1.0, 1.0], units="Msun")
    lum = unyt.unyt_array([[1.0, 0.0], [2.0, 0.0]], units="dimensionless")
    cyl = unyt.unyt_array(np.ones((2, 2, 3)), units="km/s")

    with np.errstate(divide="raise", invalid="raise"):
        Ltot, kappa, mcr, lcr = (
            get_angular_momentum_and_kappa_corot_luminosity_weighted(
                mass,
                pos,
                vel,
                lum,
                do_counterrot_mass=True,
                do_counterrot_luminosity=True,
            )
        )
        vrot = get_rotation_velocity_luminosity_weighted(lum, cyl[:, :, 1])
        vdisp = get_cylindrical_velocity_dispersion_vector_luminosity_weighted(lum, cyl)

    assert np.all(np.isfinite(Ltot.value))
    assert np.all(np.isfinite(kappa.value))
    assert vrot[1].value == 0.0
    assert np.all(vdisp[1].value == 0.0)


def test_cylindrical_kinematics_signed_sum_and_zero_band():
    # B14: Lstar = [1, -1, 0] has signed sum 0 but is a valid non-zero vector;
    # a single zero-L band in Lstar_luminosity_weighted must not crash build_rotation_matrix.
    pos = unyt.unyt_array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], units="kpc")
    vel = unyt.unyt_array([[0.0, 5.0, 5.0], [0.0, -5.0, -5.0]], units="km/s")
    vcom = unyt.unyt_array([0.0, 0.0, 0.0], units="km/s")
    mass = unyt.unyt_array([1.0, 1.0], units="Msun")
    Lstar = unyt.unyt_array([1.0, -1.0, 0.0], units="Msun * kpc * km/s")
    lum = unyt.unyt_array([[1.0, 0.0], [1.0, 0.0]], units="dimensionless")
    Llum = unyt.unyt_array([1.0, -1.0, 0.0, 0.0, 0.0, 0.0], units="Msun * kpc * km/s")

    for cls in (ApertureParticleData, SubhaloParticleData):
        obj = _make_stub_part_data(
            cls,
            Nstar=2,
            pos_star=pos,
            vel_star=vel,
            vcom_star=vcom,
            mass_star=mass,
            Lstar=Lstar,
            stellar_luminosities=lum,
            Lstar_luminosity_weighted=Llum,
        )
        with np.errstate(divide="raise", invalid="raise"):
            assert obj.star_cylindrical_velocities is not None
            assert obj.StellarRotationalVelocity is not None
            cyl_lw = obj.star_cylindrical_velocities_luminosity_weighted
            assert cyl_lw is not None
            assert np.all(cyl_lw[1].value == 0.0)
            assert obj.StellarRotationalVelocityLuminosityWeighted is not None


def test_dtot_single_particle_returns_none():
    # B15: 1-particle (or L == 0) systems must return None, not D/T == 1.0
    m1 = unyt.unyt_array([1.0], units="Msun")
    p1 = unyt.unyt_array([[1.0, 0.0, 0.0]], units="kpc")
    v1 = unyt.unyt_array([[0.0, 0.0, 0.0]], units="km/s")
    vcom = unyt.unyt_array([0.0, 0.0, 0.0], units="km/s")
    M1 = unyt.unyt_quantity(1.0, units="Msun")

    for cls in (SOParticleData, ApertureParticleData, SubhaloParticleData):
        obj = _make_stub_part_data(
            cls,
            Ngas=1,
            Mgas=M1,
            gas_masses=m1,
            mass_gas=m1,
            gas_pos=p1,
            pos_gas=p1,
            gas_vel=v1,
            vel_gas=v1,
            vcom_gas=vcom,
            Nstar=1,
            Mstar=M1,
            star_masses=m1,
            mass_star=m1,
            star_pos=p1,
            pos_star=p1,
            star_vel=v1,
            vel_star=v1,
            vcom_star=vcom,
        )
        assert obj.DtoTgas is None
        assert obj.DtoTstar is None


def test_subhalo_stellar_age_lw_zero_luminosity():
    # B16: SubhaloParticleData.stellar_age_lw must return None when total r-band luminosity is 0
    class _FakeSnapDsets:
        def get_column_index(self, dset, col):
            return 0

    obj = _make_stub_part_data(
        SubhaloParticleData,
        Nstar=2,
        stellar_luminosities=unyt.unyt_array([[0.0], [0.0]], units="dimensionless"),
        stellar_ages=unyt.unyt_array([10.0, 20.0], units="Myr"),
        snapshot_datasets=_FakeSnapDsets(),
    )
    with np.errstate(divide="raise", invalid="raise"):
        assert obj.stellar_age_lw is None


def test_kappa_corot_negative_roundoff_ri2_masked():
    # B37: collinear particle with tiny negative Ri2 = r2 - rdotL^2 must be masked out
    # Construct Ltot along (1, 1, 1) with particle 0 nearly along (1, 1, 1) where
    # float64 r2 - rdotL^2 is negative while Li > 0.
    pos = np.array(
        [[0.0, 0.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]], dtype=np.float64
    )
    vel = np.array(
        [[0.0, 0.0, 0.0], [1.0, 1.0, -2.0], [-1.0, -1.0, 2.0]], dtype=np.float64
    )
    mass = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    Ldir = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    # Find a float64 vector along Ldir with r2 - (r . Ldir)^2 < 0 and tiny Li > 0
    for k in range(1, 500):
        pv = np.array([float(k), float(k), float(k)])
        ri2 = np.sum(pv**2) - (np.dot(pv, Ldir)) ** 2
        if ri2 < 0.0:
            pos[0] = pv
            # Velocity perturbation along (1, -1, 0) gives tiny Li > 0 while keeping Ri2 < 0
            vel[0] = np.array([1e-12, -1e-12, 0.0])
            break
    # Verify our test vector actually triggers negative Ri2 with Li > 0
    Ltot = (mass[:, None] * np.cross(pos, vel)).sum(axis=0)
    Ldir_act = Ltot / np.linalg.norm(Ltot)
    assert np.sum(pos[0] ** 2) - (np.dot(pos[0], Ldir_act)) ** 2 < 0.0
    assert np.dot(np.cross(pos[0], vel[0]), Ldir_act) > 0.0

    _, kappa = get_angular_momentum_and_kappa_corot_weighted(
        unyt.unyt_array(mass, units="Msun"),
        unyt.unyt_array(pos, units="kpc"),
        unyt.unyt_array(vel, units="km/s"),
    )
    assert 0.0 <= float(kappa.value) <= 1.0 + 1e-6
