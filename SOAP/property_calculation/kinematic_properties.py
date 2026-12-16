#! /usr/bin/env python

"""
kinematic_properties.py

Some utility functions to compute kinematic properies for particle
distributions.

We put them in a separate file to facilitate unit testing.
"""

import math
import numpy as np
from typing import Optional, Union, Tuple
import unyt


def get_weighted_rotation_velocity(
    particle_weights: unyt.unyt_array, particle_azimuthal_velocities: unyt.unyt_array
) -> unyt.unyt_quantity:
    """
    Get the weighted average azimuthal velocity of a particle distribution.

    Parameters:
     - particle_weights: unyt.unyt_array
       Weight assigned to each particle.
     - particle_azimuthal_velocities: unyt.unyt_array
       Azimuthal velocity of each particle.

    Returns:
     - Weighted average of the azimuthal velocity of particles.
    """
    return (particle_weights * particle_azimuthal_velocities).sum()


def get_rotation_velocity_mass_weighted(
    particle_masses, particle_azimuthal_velocities
) -> unyt.unyt_quantity:
    """
    Return the mass-weighted average azimuthal velocity of a particle distribution.

    Parameters:
     - particle_masses: unyt.unyt_array
       Mass of particle.
     - particle_azimuthal_velocities: unyt.unyt_array
       Azimuthal velocity of each particle.

    Returns:
     - Mass-weighted average of the azimuthal velocity of particles.
    """
    mass_weights = particle_masses / particle_masses.sum()
    return get_weighted_rotation_velocity(mass_weights, particle_azimuthal_velocities)


def get_rotation_velocity_luminosity_weighted(
    particle_luminosities: unyt.unyt_array,
    particle_azimuthal_velocities: unyt.unyt_array,
) -> unyt.unyt_array:
    """
    Return the luminosity-weighted average azimuthal velocity of a particle distribution, for each
    provided luminosity band.

    Parameters:
     - particle_luminosities: unyt.unyt_array
       Luminosity of each particle in the provided bands.
     - particle_azimuthal_velocities: unyt.unyt_array
       Azimuthal velocity of each particle, pre-computed for each luminosity band.

    Returns:
     - Luminosity-weighted average of the azimuthal velocity of particles, with a value for each band.
    """

    number_luminosity_bands = particle_luminosities.shape[1]
    rotation_velocities = (
        np.zeros(number_luminosity_bands) * particle_azimuthal_velocities.units
    )

    for i_band, (
        particle_luminosities_i_band,
        particle_azimuthal_velocities_i_band,
    ) in enumerate(zip(particle_luminosities.T, particle_azimuthal_velocities)):
        luminosity_weights = (
            particle_luminosities_i_band / particle_luminosities_i_band.sum()
        )
        rotation_velocities[i_band] = get_weighted_rotation_velocity(
            luminosity_weights, particle_azimuthal_velocities_i_band
        )

    return rotation_velocities


def get_velocity_dispersion_matrix(
    mass_fraction: unyt.unyt_array,
    velocity: unyt.unyt_array,
    ref_velocity: unyt.unyt_array,
) -> unyt.unyt_array:
    """
    Compute the velocity dispersion matrix for the particles with the given
    fractional mass (particle mass divided by total mass) and velocity, using
    the given reference velocity as the centre of mass velocity.

    The result is a 6 element vector containing the unique components XX, YY,
    ZZ, XY, XZ and YZ of the velocity dispersion matrix.

    Parameters:
     - mass_fraction: unyt.unyt_array
       Fractional mass of the particles (mass/mass.sum()).
     - velocity: unyt.unyt_array
       Velocity of the particles.
     - ref_velocity: unyt.unyt_array
       Reference point in velocity space. velocity and ref_velocity are assumed
       to use the same reference point upon entry into this function.

    Returns an array with 6 elements: the XX, YY, ZZ, XY, XZ and YZ components
    of the velocity dispersion matrix.
    """

    result = unyt.unyt_array(np.zeros(6), dtype=np.float32, units=velocity.units**2)

    vrel = velocity - ref_velocity[None, :]
    result[0] += (mass_fraction * vrel[:, 0] * vrel[:, 0]).sum()
    result[1] += (mass_fraction * vrel[:, 1] * vrel[:, 1]).sum()
    result[2] += (mass_fraction * vrel[:, 2] * vrel[:, 2]).sum()
    result[3] += (mass_fraction * vrel[:, 0] * vrel[:, 1]).sum()
    result[4] += (mass_fraction * vrel[:, 0] * vrel[:, 2]).sum()
    result[5] += (mass_fraction * vrel[:, 1] * vrel[:, 2]).sum()

    return result


def get_weighted_cylindrical_velocity_dispersion_vector(
    particle_weights: unyt.unyt_array,
    particle_cylindrical_velocities: unyt.unyt_array,
) -> unyt.unyt_array:
    """
    Compute the velocity dispersion along the radial, azimuthal and vertical
    directions for the input particles and their specified weights.

    Parameters:
     - particle_weights: unyt.unyt_array
       Weight assigned to each particle.
     - particle_cylindrical_velocities: unyt.unyt_array
       Velocity of the particles in a cylindrical coordinate system.

    Returns a 3 element vector containing [sigma_r, sigma_phi, sigma_z].
    """

    # This implementation of standard deviation is more numerically stable than using <x^2> - <x>^2
    mean_velocity = (particle_weights[:, None] * particle_cylindrical_velocities).sum(
        axis=0
    )
    squared_velocity_dispersion = (
        particle_weights[:, None]
        * (particle_cylindrical_velocities - mean_velocity) ** 2
    ).sum(axis=0)

    return np.sqrt(squared_velocity_dispersion)


def get_cylindrical_velocity_dispersion_vector_mass_weighted(
    particle_masses: unyt.unyt_array,
    particle_cylindrical_velocities: unyt.unyt_array,
) -> unyt.unyt_array:
    """
    Compute the mass-weighted velocity dispersion along the radial, azimuthal and vertical
    directions for the input particles.

    Parameters:
     - particle_masses: unyt.unyt_array
       Mass of each particle.
     - particle_cylindrical_velocities: unyt.unyt_array
       Velocity of each particle in a cylindrical coordinate system.

    Returns a 3 element vector containing [sigma_r, sigma_phi, sigma_z].
    """
    mass_weights = particle_masses / particle_masses.sum()
    return get_weighted_cylindrical_velocity_dispersion_vector(
        mass_weights, particle_cylindrical_velocities
    )


def get_cylindrical_velocity_dispersion_vector_luminosity_weighted(
    particle_luminosities: unyt.unyt_array,
    particle_cylindrical_velocities: unyt.unyt_array,
) -> unyt.unyt_array:
    """
    Compute the luminosity-weighted velocity dispersion along the radial, azimuthal and vertical
    directions for the input particles. We return a vector for each luminosity band.

    Parameters:
     - particle_luminosities: unyt.unyt_array
       Luminosity of each particle in different luminosity bands.
     - particle_cylindrical_velocities: unyt.unyt_array
       Velocity of each particle in a cylindrical coordinate system, which varies between different
       luminosity bands.

    Returns a 3 element vector for each luminosity band, which contains [sigma_r, sigma_phi, sigma_z].
    The velocity dispersion vectors for each band are appended to the same vector, hence the shape is
    (number_luminosity_bands, 3).
    """

    number_luminosity_bands = particle_luminosities.shape[1]
    velocity_dispersion_vectors = (
        np.zeros((number_luminosity_bands, 3)) * particle_cylindrical_velocities.units
    )

    for i_band, (
        particle_luminosities_i_band,
        particle_cylindrical_velocities_i_band,
    ) in enumerate(zip(particle_luminosities.T, particle_cylindrical_velocities)):
        luminosity_weights = (
            particle_luminosities_i_band / particle_luminosities_i_band.sum()
        )
        velocity_dispersion_vectors[i_band] = (
            get_weighted_cylindrical_velocity_dispersion_vector(
                luminosity_weights, particle_cylindrical_velocities_i_band
            )
        )

    return velocity_dispersion_vectors


def get_angular_momentum(
    mass: unyt.unyt_array,
    position: unyt.unyt_array,
    velocity: unyt.unyt_array,
    ref_position: Union[None, unyt.unyt_array] = None,
    ref_velocity: Union[None, unyt.unyt_array] = None,
) -> unyt.unyt_array:
    """
    Compute the total angular momentum vector for the particles with the given
    masses, positions and velocities, and using the given reference position
    and velocity as the centre of mass (velocity).

    Parameters:
     - mass: unyt.unyt_array
       Masses of the particles.
     - position: unyt.unyt_array
       Position of the particles.
     - velocity: unyt.unyt_array
       Velocities of the particles.
     - ref_position: unyt.unyt_array or None
       Reference position used as centre for the angular momentum calculation.
       position and ref_position are assumed to use the same reference point upon
       entry into this function. If None, position is assumed to be already using
       the desired referece point.
     - ref_velocity: unyt.unyt_array or None
       Reference point in velocity space for the angular momentum calculation.
       velocity and ref_velocity are assumed to use the same reference point upon
       entry into this function. If None, velocity is assumed to be already using
       the desired reference point.

    Returns the total angular momentum vector.
    """

    if ref_position is None:
        prel = position
    else:
        prel = position - ref_position[None, :]
    if ref_velocity is None:
        vrel = velocity
    else:
        vrel = velocity - ref_velocity[None, :]
    return (mass[:, None] * np.cross(prel, vrel)).sum(axis=0)


# Cache newton_G unyt.Unit per (registry, mass_units, radius_units) to avoid repeated parsing
_G_CACHE = {}


def _get_G_value(registry, mass_units, radius_units):
    key = (id(registry), mass_units, radius_units)
    val = _G_CACHE.get(key)
    if val is None:
        G_unit = unyt.Unit("newton_G", registry=registry)
        g_qty = unyt.unyt_quantity(1.0, units=G_unit, registry=registry)
        val = (g_qty, G_unit)
        _G_CACHE[key] = val
    return val


def get_angular_momentum_and_kappa_corot_weighted(
    particle_masses: unyt.unyt_array,
    particle_positions: unyt.unyt_array,
    particle_velocities: unyt.unyt_array,
    particle_weights: Union[None, unyt.unyt_array] = None,
    reference_position: Union[None, unyt.unyt_array] = None,
    reference_velocity: Union[None, unyt.unyt_array] = None,
    do_counterrot_mass: bool = False,
    do_counterrot_weight: bool = False,
) -> Union[
    Tuple[unyt.unyt_array, unyt.unyt_array],
    Tuple[unyt.unyt_array, unyt.unyt_array, unyt.unyt_array],
    Tuple[unyt.unyt_array, unyt.unyt_array, unyt.unyt_array, unyt.unyt_array],
]:
    """
    Get the total angular momentum vector and kappa_corot (Correa et al., 2017)
    for the particles with the given masses, positions, velocities and weights.
    It uses the given reference position and velocity as the spatial and velocity
    centres. It optionally returns the total mass and total weight value of
    counterrotating particles.
    """
    # Strip unyt once so cross products and projections run on raw float64 arrays
    reg = particle_masses.units.registry
    m = np.asarray(particle_masses.value, dtype=np.float64)
    p = np.asarray(particle_positions.value, dtype=np.float64)
    v = np.asarray(particle_velocities.value, dtype=np.float64)

    if reference_position is not None:
        p = (
            p
            - np.asarray(
                reference_position.to_value(particle_positions.units), dtype=np.float64
            )[None, :]
        )
    if reference_velocity is not None:
        v = (
            v
            - np.asarray(
                reference_velocity.to_value(particle_velocities.units), dtype=np.float64
            )[None, :]
        )

    # Specific (r x v) and mass-weighted particle angular momenta
    rxv = np.cross(p, v)
    Lpart = m[:, None] * rxv

    # When custom weights are provided, weight specific angular momentum and scale
    # by weighted_total_mass to preserve angular-momentum units.
    if particle_weights is not None:
        w = np.asarray(particle_weights.value, dtype=np.float64)
        w_sum = float(w.sum())
        w_norm = w / w_sum
        weighted_total_mass = float(np.dot(w_norm, m)) * m.shape[0]
        Ltot_v = weighted_total_mass * (w_norm @ rxv)
    else:
        Ltot_v = Lpart.sum(axis=0)

    Lnrm = math.sqrt(
        Ltot_v[0] * Ltot_v[0] + Ltot_v[1] * Ltot_v[1] + Ltot_v[2] * Ltot_v[2]
    )

    kappa_val = 0.0
    m_cr_val = 0.0
    w_cr_val = 0.0

    if Lnrm > 0.0:
        # Total kinetic energy K = 0.5 * sum(m * |v|^2)
        K = 0.5 * float(np.einsum("i,ij,ij->", m, v, v))
        if K > 0.0 or do_counterrot_mass or do_counterrot_weight:
            # Project particle angular momenta onto the unit total angular momentum axis
            Ldir = Ltot_v / Lnrm
            Li = Lpart @ Ldir

            if K > 0.0:
                # Squared distance perpendicular to Ldir: R_i^2 = r^2 - (r . Ldir)^2
                r2 = np.einsum("ij,ij->i", p, p)
                rdotL = p @ Ldir
                Ri2 = r2 - rdotL * rdotL
                # Exclude particles on the rotation axis (Ri2 == 0) and counter-rotating ones
                corot = (Ri2 != 0.0) & (Li > 0.0)
                if np.any(corot):
                    Kcorot = 0.5 * float(
                        np.sum(Li[corot] ** 2 / (m[corot] * Ri2[corot]))
                    )
                    kappa_val = Kcorot / K

            if do_counterrot_mass:
                m_cr_val = float(m[Li < 0.0].sum())

            if do_counterrot_weight:
                w_cr_val = float(w[Li < 0.0].sum())

    Ltot = unyt.unyt_array(
        Ltot_v,
        units=particle_masses.units
        * particle_positions.units
        * particle_velocities.units,
        registry=reg,
    )
    kappa_corot = unyt.unyt_array(
        kappa_val, dtype=np.float32, units="dimensionless", registry=reg
    )

    if do_counterrot_mass and do_counterrot_weight:
        M_counterrot = unyt.unyt_array(
            m_cr_val, dtype=np.float32, units=particle_masses.units, registry=reg
        )
        W_counterrot = unyt.unyt_array(
            w_cr_val, dtype=np.float32, units=particle_weights.units, registry=reg
        )
        return Ltot, kappa_corot, M_counterrot, W_counterrot
    elif do_counterrot_weight:
        W_counterrot = unyt.unyt_array(
            w_cr_val, dtype=np.float32, units=particle_weights.units, registry=reg
        )
        return Ltot, kappa_corot, W_counterrot
    elif do_counterrot_mass:
        M_counterrot = unyt.unyt_array(
            m_cr_val, dtype=np.float32, units=particle_masses.units, registry=reg
        )
        return Ltot, kappa_corot, M_counterrot
    else:
        return Ltot, kappa_corot


def get_angular_momentum_and_kappa_corot_mass_weighted(
    particle_masses: unyt.unyt_array,
    particle_positions: unyt.unyt_array,
    particle_velocities: unyt.unyt_array,
    reference_position: Union[None, unyt.unyt_array] = None,
    reference_velocity: Union[None, unyt.unyt_array] = None,
    do_counterrot_mass: bool = False,
) -> Union[
    Tuple[unyt.unyt_array, unyt.unyt_quantity],
    Tuple[unyt.unyt_array, unyt.unyt_quantity, unyt.unyt_quantity],
]:
    """
    Get the total angular momentum vector and kappa_corot (Correa et al., 2017)
    for the particles with the given masses, positions and velocities, and using
    the given reference position and velocity as centre of mass (velocity). It
    optionally returns the total mass of counterrotating particles.
    """
    return get_angular_momentum_and_kappa_corot_weighted(
        particle_masses=particle_masses,
        particle_positions=particle_positions,
        particle_velocities=particle_velocities,
        reference_position=reference_position,
        reference_velocity=reference_velocity,
        do_counterrot_mass=do_counterrot_mass,
    )


def get_angular_momentum_and_kappa_corot_luminosity_weighted(
    particle_masses: unyt.unyt_array,
    particle_positions: unyt.unyt_array,
    particle_velocities: unyt.unyt_array,
    particle_luminosities: unyt.unyt_array,
    reference_position: Union[None, unyt.unyt_array] = None,
    reference_velocity: Union[None, unyt.unyt_array] = None,
    do_counterrot_mass: bool = False,
    do_counterrot_luminosity: bool = False,
) -> Union[
    Tuple[unyt.unyt_array, unyt.unyt_array],
    Tuple[unyt.unyt_array, unyt.unyt_array, unyt.unyt_array],
    Tuple[unyt.unyt_array, unyt.unyt_array, unyt.unyt_array, unyt.unyt_array],
]:
    """
    Get the total angular momentum vector and kappa_corot (Correa et al., 2017)
    for the particles with the given masses, positions, velocities and luminosities,
    and using the given reference position and velocity as the spatial and velocity
    centres. It optionally returns the total mass and total luminosity of counterrotating
    particles.
    """
    reg = particle_masses.units.registry
    m = np.asarray(particle_masses.value, dtype=np.float64)
    p = np.asarray(particle_positions.value, dtype=np.float64)
    v = np.asarray(particle_velocities.value, dtype=np.float64)
    L = np.asarray(particle_luminosities.value, dtype=np.float64)

    if reference_position is not None:
        p = (
            p
            - np.asarray(
                reference_position.to_value(particle_positions.units), dtype=np.float64
            )[None, :]
        )
    if reference_velocity is not None:
        v = (
            v
            - np.asarray(
                reference_velocity.to_value(particle_velocities.units), dtype=np.float64
            )[None, :]
        )

    # Compute band-independent kinematic quantities ONCE across all luminosity bands
    rxv = np.cross(p, v)
    Lpart = m[:, None] * rxv
    K = 0.5 * float(np.einsum("i,ij,ij->", m, v, v))
    r2 = np.einsum("ij,ij->i", p, p)

    number_luminosity_bands = L.shape[1]
    Ltot_out = np.zeros(3 * number_luminosity_bands, dtype=np.float32)
    kappa_out = np.zeros(number_luminosity_bands, dtype=np.float32)
    if do_counterrot_mass:
        M_cr_out = np.zeros(number_luminosity_bands, dtype=np.float32)
    if do_counterrot_luminosity:
        L_cr_out = np.zeros(number_luminosity_bands, dtype=np.float32)

    # Compute luminosity-weighted total angular momentum for all bands in one matmul
    L_sums = L.sum(axis=0)
    w_norm = L / L_sums[None, :]
    wt_mass = (m @ w_norm) * m.shape[0]
    Ltot_all = (w_norm.T @ rxv) * wt_mass[:, None]

    # Project shared Lpart and positions onto each band's angular momentum axis
    for i_band in range(number_luminosity_bands):
        lt = Ltot_all[i_band]
        Ltot_out[3 * i_band : 3 * (i_band + 1)] = lt
        lnrm = math.sqrt(lt[0] * lt[0] + lt[1] * lt[1] + lt[2] * lt[2])
        if lnrm > 0.0:
            Ldir = lt / lnrm
            Li = Lpart @ Ldir
            if K > 0.0:
                rdotL = p @ Ldir
                Ri2 = r2 - rdotL * rdotL
                corot = (Ri2 != 0.0) & (Li > 0.0)
                if np.any(corot):
                    Kcorot = 0.5 * float(
                        np.sum(Li[corot] ** 2 / (m[corot] * Ri2[corot]))
                    )
                    kappa_out[i_band] = Kcorot / K
            if do_counterrot_mass or do_counterrot_luminosity:
                neg = Li < 0.0
                if do_counterrot_mass:
                    M_cr_out[i_band] = float(m[neg].sum())
                if do_counterrot_luminosity:
                    L_cr_out[i_band] = float(L[neg, i_band].sum())

    Ltot = unyt.unyt_array(
        Ltot_out,
        dtype=np.float32,
        units=particle_masses.units
        * particle_positions.units
        * particle_velocities.units,
        registry=reg,
    )
    kappa_corot = unyt.unyt_array(
        kappa_out, dtype=np.float32, units="dimensionless", registry=reg
    )

    if do_counterrot_mass and do_counterrot_luminosity:
        M_counterrot = unyt.unyt_array(
            M_cr_out, dtype=np.float32, units=particle_masses.units, registry=reg
        )
        L_counterrot = unyt.unyt_array(
            L_cr_out,
            dtype=np.float32,
            units=particle_luminosities.units,
            registry=particle_luminosities.units.registry,
        )
        return Ltot, kappa_corot, M_counterrot, L_counterrot
    elif do_counterrot_luminosity:
        L_counterrot = unyt.unyt_array(
            L_cr_out,
            dtype=np.float32,
            units=particle_luminosities.units,
            registry=particle_luminosities.units.registry,
        )
        return Ltot, kappa_corot, L_counterrot
    elif do_counterrot_mass:
        M_counterrot = unyt.unyt_array(
            M_cr_out, dtype=np.float32, units=particle_masses.units, registry=reg
        )
        return Ltot, kappa_corot, M_counterrot
    else:
        return Ltot, kappa_corot


def get_vmax(
    mass: unyt.unyt_array,
    radius: unyt.unyt_array,
    nskip: int = 0,
    isort: Optional[np.ndarray] = None,
) -> Tuple[unyt.unyt_quantity, unyt.unyt_quantity]:
    """
    Get the maximum circular velocity of a particle distribution.

    The value is computed from the cumulative mass profile after
    sorting the particles by radius, as
     vmax = sqrt(G*M/r)

    Parameters:
     - mass: unyt.unyt_array
       Mass of the particles.
     - radius: unyt.unyt_array
       Radius of the particles.
     - nskip: int
       Number of particles to skip
     - isort: np.ndarray or None
       Optional precomputed argsort of `radius`.

    Returns:
     - Radius at which the maximum circular velocity is reached.
     - Maximum circular velocity.
    """
    reg = mass.units.registry
    _, G = _get_G_value(reg, mass.units, radius.units)

    r_val = np.asarray(radius.value, dtype=np.float64)
    m_val = np.asarray(mass.value, dtype=np.float64)
    if isort is None:
        isort = np.argsort(r_val)
    ordered_radius = r_val[isort]
    cumulative_mass = np.cumsum(m_val[isort], dtype=np.float64)

    # Match np.argmin(np.isclose(ordered_radius, 0.0, atol=1e-8)) in O(log N)
    # Note: if all elements are <= 1e-8, original np.argmin returns 0, then
    # ordered_radius[0] == 0 catches exact zeros. Preserve exact behavior:
    zero_end = int(np.searchsorted(ordered_radius, 1e-8, side="right"))
    if zero_end == ordered_radius.shape[0]:
        zero_end = 0
    nskip = max(nskip, zero_end)

    ordered_radius = ordered_radius[nskip:]
    if ordered_radius.shape[0] == 0 or ordered_radius[0] == 0.0:
        return (
            unyt.unyt_quantity(0.0, units=radius.units, registry=reg),
            np.sqrt(
                unyt.unyt_quantity(
                    0.0, units=G * mass.units / radius.units, registry=reg
                )
            ),
        )
    cumulative_mass = cumulative_mass[nskip:]
    v_over_G = cumulative_mass / ordered_radius
    imax = int(np.argmax(v_over_G))
    r_vmax = unyt.unyt_quantity(
        float(ordered_radius[imax]), units=radius.units, registry=reg
    )
    vmax = np.sqrt(
        unyt.unyt_quantity(
            float(v_over_G[imax]), units=G * mass.units / radius.units, registry=reg
        )
    )
    return r_vmax, vmax


if __name__ == "__main__":
    """
    Standalone version.
    """
    pass
