#! /usr/bin/env python

"""
half_mass_radius.py

Utility functions to compute the half mass or half light radius of a particle
distribution.

We put this in a separate file to facilitate unit testing.
"""

from typing import Optional
import numpy as np
import unyt


def _half_weight_from_sorted(
    sorted_radius: np.ndarray,
    sorted_weights: np.ndarray,
    total_weight_val: float,
) -> float:
    """
    Pure-NumPy core: find half-weight radius given radii and weights already
    sorted by ascending radius.
    """
    if total_weight_val == 0.0 or sorted_weights.shape[0] < 1:
        return 0.0

    # Compute cumulative weight in float64 to avoid precision/overflow issues
    target_weight = 0.5 * total_weight_val
    cumulative_weights = np.cumsum(sorted_weights, dtype=np.float64)

    # Consistency check: allow small sum vs cumsum ordering differences
    if cumulative_weights[-1] < 0.998 * total_weight_val:
        raise RuntimeError(
            "Weights sum up to less than the given total weight value:"
            f" cumulative_weights[-1] = {cumulative_weights[-1]},"
            f" total_weights = {total_weight_val}!"
        )

    # Locate the first bin where cumulative weight reaches 0.5 * total_weight in O(log N)
    ihalf = int(np.searchsorted(cumulative_weights, target_weight, side="left"))
    if ihalf == 0:
        rmin = 0.0
        wmin = 0.0
    else:
        rmin = float(sorted_radius[ihalf - 1])
        wmin = float(cumulative_weights[ihalf - 1])
    rmax = float(sorted_radius[ihalf])
    wmax = float(cumulative_weights[ihalf])

    # Linearly interpolate within the bracketing bin (midpoint if weights coincide)
    if wmin == wmax:
        half_weight_radius = 0.5 * (rmin + rmax)
    else:
        half_weight_radius = rmin + (target_weight - wmin) / (wmax - wmin) * (
            rmax - rmin
        )

    # Sanity check that the interpolated radius does not exceed the outermost particle
    if half_weight_radius > float(sorted_radius[-1]):
        raise RuntimeError(
            "Half weight radius larger than input radii:"
            f" half_mass_radius = {half_weight_radius},"
            f" sorted_radius[-1] = {sorted_radius[-1]}!"
            f" ihalf = {ihalf}, Npart = {len(sorted_radius)},"
            f" target_weight = {target_weight},"
            f" rmin = {rmin}, rmax = {rmax},"
            f" WeightMin = {wmin}, WeightMax = {wmax}"
        )

    return half_weight_radius


def get_half_weight_radius(
    radius: unyt.unyt_array,
    weights: unyt.unyt_array,
    total_weight: unyt.unyt_quantity,
    isort: Optional[np.ndarray] = None,
) -> unyt.unyt_quantity:
    """
    Get the radius that encloses half of the total weight of the given particle distribution.

    Parameters:
     - radius: unyt.unyt_array
       Radii of the particles.
     - weights: unyt.unyt_array
       Weight of individual particles.
     - total_weight: unyt.unyt_quantity
       Total weight of the particles. Should be weights.sum().
     - isort: np.ndarray or None
       Optional precomputed argsort of `radius`.

    Returns the radius that encloses half of the summed weight.
    """
    reg = radius.units.registry
    total_val = float(total_weight.to_value(weights.units))
    if total_val == 0.0 or len(weights) < 1:
        return unyt.unyt_quantity(0.0, units=radius.units, registry=reg)

    r_val = np.asarray(radius.value, dtype=np.float64)
    w_val = np.asarray(weights.value, dtype=np.float64)
    if isort is None:
        isort = np.argsort(r_val)
    val = _half_weight_from_sorted(r_val[isort], w_val[isort], total_val)
    return unyt.unyt_quantity(val, units=radius.units, registry=reg)


def get_half_mass_radius(
    radius: unyt.unyt_array,
    mass: unyt.unyt_array,
    total_mass: unyt.unyt_quantity,
    isort: Optional[np.ndarray] = None,
) -> unyt.unyt_quantity:
    """
    Get the half mass radius of the given particle distribution.
    """
    return get_half_weight_radius(radius, mass, total_mass, isort=isort)


def get_half_light_radius(
    radius: unyt.unyt_array,
    band_luminosity: unyt.unyt_array,
    total_band_luminosites: unyt.unyt_array,
    isort: Optional[np.ndarray] = None,
) -> unyt.unyt_array:
    """
    Get the half light radius of the given particle distribution for the 9 GAMA
    bands. Sorts `radius` once and reuses the ordering across all bands.
    """
    reg = radius.units.registry
    n_bands = total_band_luminosites.shape[0]
    out = np.zeros(n_bands, dtype=np.float64)

    if len(radius) < 1:
        return unyt.unyt_array(out, units=radius.units, registry=reg)

    r_val = np.asarray(radius.value, dtype=np.float64)
    lum_val = np.asarray(band_luminosity.value, dtype=np.float64)
    tot_val = np.asarray(
        total_band_luminosites.to_value(band_luminosity.units), dtype=np.float64
    )

    # Sort radii once and reuse the sorted order across all luminosity bands
    if isort is None:
        isort = np.argsort(r_val)
    sorted_r = r_val[isort]
    sorted_lum = lum_val[isort]

    for i_band in range(n_bands):
        out[i_band] = _half_weight_from_sorted(
            sorted_r, sorted_lum[:, i_band], float(tot_val[i_band])
        )

    return unyt.unyt_array(out, units=radius.units, registry=reg)
