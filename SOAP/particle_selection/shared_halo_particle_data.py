#!/bin/env python

"""
shared_halo_particle_data.py

Particle arrays shared between the aperture, projected aperture, subhalo and
spherical overdensity property calculations of a single halo.

All of those calculations start by concatenating the same per particle
quantities (masses, positions, velocities and particle types) for either the
gravitationally bound particles of the halo (exclusive apertures, projected
apertures and the bound subhalo) or for every particle in the search radius
(inclusive apertures). Doing that once per halo instead of once per
calculation avoids repeating the work for every aperture.

Quantities derived from those arrays are implemented as lazy properties, so a
calculation which does not need one never pays for it: the projected radii are
only computed if a projected aperture asks for them, and the softening and the
(3D) radius only if an aperture or the bound subhalo does.
"""

from typing import Dict, List

import numpy as np
from numpy.typing import NDArray
import unyt

from SOAP.core.dataset_names import mass_dataset
from SOAP.core.lazy_properties import lazy_property
from SOAP.core.snapshot_datasets import SnapshotDatasets


class SharedHaloParticleData:
    """
    Concatenated particle arrays for a single halo.

    One of these objects covers every calculation which sees the same set of
    particles, which is determined by "inclusive": exclusive apertures,
    projected apertures and the bound subhalo all use the gravitationally
    bound particles of the halo, while inclusive apertures use every particle
    that was read in.

    Note that the order of the concatenated arrays is set by types_present, so
    calculations may only share one of these objects if they use the same
    particle types in the same order. That is what the cache key in
    SharedParticleData accounts for.
    """

    def __init__(
        self,
        input_halo: Dict,
        data: Dict,
        types_present: List[str],
        inclusive: bool,
        snapshot_datasets: SnapshotDatasets,
        softening_of_parttype: unyt.unyt_array,
    ):
        """
        Constructor.

        Parameters:
         - input_halo: Dict
           Dictionary containing properties of the halo read from the halo
           catalogue.
         - data: Dict
           Dictionary containing particle data.
         - types_present: List
           List of all particle types (e.g. 'PartType0') that are present in the
           data dictionary.
         - inclusive: bool
           Whether or not to include particles that are not gravitationally
           bound to the subhalo.
         - snapshot_datasets: SnapshotDatasets
           Object containing metadata about the datasets in the snapshot, like
           appropriate aliases and column names.
         - softening_of_parttype: unyt.unyt_array
           Softening length of each particle types
        """
        self.input_halo = input_halo
        self.data = data
        # Neutrinos are not part of the concatenated arrays: they only
        # contribute to the spherical overdensity radius and to neutrino
        # specific properties, and are handled separately below.
        self.types_present = [t for t in types_present if t != "PartType6"]
        self.has_neutrinos = "PartType6" in data
        self.inclusive = inclusive
        self.snapshot_datasets = snapshot_datasets
        self.softening_of_parttype = softening_of_parttype
        self.centre = input_halo["cofp"]
        self.index = input_halo["index"]
        self.in_halo_masks = {}
        self.compute_basics()

    def get_dataset(self, name: str) -> unyt.unyt_array:
        """
        Local wrapper for SnapshotDatasets.get_dataset().
        """
        return self.snapshot_datasets.get_dataset(name, self.data)

    def in_halo_mask(self, ptype: str) -> NDArray[bool]:
        """
        Mask which selects the particles of ptype that are included in the
        calculations: only the particles bound to this halo for exclusive
        calculations, all of them for inclusive ones.

        Parameters:
         - ptype: str
           Particle type, e.g. 'PartType0'.
        """
        if ptype not in self.in_halo_masks:
            groupnr_bound = self.get_dataset(f"{ptype}/GroupNr_bound")
            if self.inclusive:
                mask = np.ones(groupnr_bound.shape, dtype=bool)
            else:
                mask = groupnr_bound == self.index
            self.in_halo_masks[ptype] = mask
        return self.in_halo_masks[ptype]

    def compute_basics(self):
        """
        Concatenate the quantities which every calculation sharing this object
        needs, over all particle types that are present.
        """
        mass = []
        position = []
        velocity = []
        types = []
        self.nr_part_of_type = []
        self.ptype_slices = {}
        offset = 0
        centre = self.centre
        centre_units = centre.units
        centre_raw = centre.ndview
        inclusive = self.inclusive

        for ptype in self.types_present:
            m_dset = self.get_dataset(f"{ptype}/{mass_dataset(ptype)}")
            c_dset = self.get_dataset(f"{ptype}/Coordinates")
            v_dset = self.get_dataset(f"{ptype}/Velocities")
            if inclusive:
                # Avoid allocating an all-True mask and copying every dataset twice
                m_part = m_dset
                c_part = c_dset
                v_part = v_dset
            else:
                in_halo = self.in_halo_mask(ptype)
                m_part = m_dset[in_halo]
                c_part = c_dset[in_halo, :]
                v_part = v_dset[in_halo, :]

            # Shift coordinates to the halo centre in raw NumPy to avoid unyt array overhead
            c_units = c_part.units
            c_off = centre_raw if c_units is centre_units else centre.to_value(c_units)
            pos_raw = c_part.ndview - c_off[None, :]
            pos = unyt.unyt_array(
                pos_raw,
                units=c_units,
                registry=c_units.registry,
                bypass_validation=True,
            )
            mass.append(m_part)
            position.append(pos)
            velocity.append(v_part)
            nr_part = pos_raw.shape[0]
            types.append(np.full(nr_part, int(ptype[-1]), dtype=np.int32))
            self.nr_part_of_type.append((ptype, nr_part))
            # Record contiguous slice per particle type so callers avoid scanning self.types
            self.ptype_slices[int(ptype[-1])] = slice(offset, offset + nr_part)
            offset += nr_part

        self.mass = np.concatenate(mass)
        self.position = np.concatenate(position)
        self.velocity = np.concatenate(velocity)
        self.types = np.concatenate(types)

    @lazy_property
    def radius(self) -> unyt.unyt_array:
        """
        Distance of each particle from the halo centre.
        """
        pos = self.position
        p = pos.ndview
        r = np.sqrt(p[:, 0] * p[:, 0] + p[:, 1] * p[:, 1] + p[:, 2] * p[:, 2])
        return unyt.unyt_array(
            r, units=pos.units, registry=pos.units.registry, bypass_validation=True
        )

    @lazy_property
    def softening(self) -> unyt.unyt_array:
        """
        Softening length of each particle.
        """
        # Fill contiguous per-species slices directly into one pre-allocated array
        total = self.mass.shape[0]
        first_ptype = self.nr_part_of_type[0][0]
        soft_units = self.softening_of_parttype[first_ptype].units
        out = np.empty(total, dtype=np.float64)
        offset = 0
        for ptype, nr_part in self.nr_part_of_type:
            s = self.softening_of_parttype[ptype]
            val = float(s.value if s.units is soft_units else s.to_value(soft_units))
            out[offset : offset + nr_part] = val
            offset += nr_part
        return unyt.unyt_array(
            out, units=soft_units, registry=soft_units.registry, bypass_validation=True
        )

    @lazy_property
    def radius_projx(self) -> unyt.unyt_array:
        """
        Distance of each particle from the halo centre, projected along the
        x axis.
        """
        pos = self.position
        p = pos.ndview
        r = np.sqrt(p[:, 1] * p[:, 1] + p[:, 2] * p[:, 2])
        return unyt.unyt_array(
            r, units=pos.units, registry=pos.units.registry, bypass_validation=True
        )

    @lazy_property
    def radius_projy(self) -> unyt.unyt_array:
        """
        Distance of each particle from the halo centre, projected along the
        y axis.
        """
        pos = self.position
        p = pos.ndview
        r = np.sqrt(p[:, 0] * p[:, 0] + p[:, 2] * p[:, 2])
        return unyt.unyt_array(
            r, units=pos.units, registry=pos.units.registry, bypass_validation=True
        )

    @lazy_property
    def radius_projz(self) -> unyt.unyt_array:
        """
        Distance of each particle from the halo centre, projected along the
        z axis.
        """
        pos = self.position
        p = pos.ndview
        r = np.sqrt(p[:, 0] * p[:, 0] + p[:, 1] * p[:, 1])
        return unyt.unyt_array(
            r, units=pos.units, registry=pos.units.registry, bypass_validation=True
        )

    def fofid_of_particle(self, index: int) -> int:
        """
        FOF group ID of a single particle in the concatenated arrays.

        Only the particle type that particle belongs to is read, so the full
        length array of FOF IDs never has to be built just to look up one value.

        Parameters:
         - index: int
           Position of the particle in the concatenated arrays.
        """
        index = int(index)
        offset = 0
        for ptype, nr_part in self.nr_part_of_type:
            if index < offset + nr_part:
                fofid = self.get_dataset(f"{ptype}/FOFGroupIDs")
                if self.inclusive:
                    # every particle is included, so the position in the
                    # concatenated array is also the position in the raw array
                    return fofid[index - offset]
                return fofid[self.in_halo_mask(ptype)][index - offset]
            offset += nr_part
        raise IndexError(f"particle {index} is not in the concatenated arrays")

    def compute_bound_masks(self, fofid_central: int):
        """
        Flag the particles which are bound to a halo other than this one,
        separating those in the same FOF group from those in another one.

        Parameters:
         - fofid_central: int
           FOF group ID of this halo.
        """
        satellite = []
        external = []
        fofid_c_val = (
            int(fofid_central.value)
            if hasattr(fofid_central, "value")
            else int(fofid_central)
        )
        inclusive = self.inclusive
        halo_idx = self.index
        for ptype, _ in self.nr_part_of_type:
            groupnr_dset = self.get_dataset(f"{ptype}/GroupNr_bound").ndview
            fofid_dset = self.get_dataset(f"{ptype}/FOFGroupIDs").ndview
            # Skip copying full dataset when inclusive=True (all particles are kept)
            if inclusive:
                groupnr = groupnr_dset
                fofid = fofid_dset
            else:
                in_halo = self.in_halo_mask(ptype)
                groupnr = groupnr_dset[in_halo]
                fofid = fofid_dset[in_halo]
            # Particles bound to a different subhalo in the same vs. another FOF group
            bound_elsewhere = (groupnr >= 0) & (groupnr != halo_idx)
            same_fof = fofid == fofid_c_val
            satellite.append(bound_elsewhere & same_fof)
            external.append(bound_elsewhere & ~same_fof)
        self.is_bound_to_satellite = np.concatenate(satellite)
        self.is_bound_to_external = np.concatenate(external)

    def compute_mass_profile(self, cosmology: Dict):
        """
        Compute the cumulative mass profile used to determine the SO radius.

        Adds the contribution from neutrinos (if present) to the masses and
        radii, sorts the particles by radius, and computes the cumulative mass
        profile and the mean density within the radius of each particle. Also
        determines the FOF ID of this object from its central particle, and
        uses that to flag the particles which are bound to another halo.

        None of this depends on the density threshold of an individual SO
        variation, so it is computed once and used by all of them. It is a
        method rather than a lazy property because it needs the cosmology,
        which the aperture calculations that also use this object do not have.
        Repeated calls after the first are no-ops.

        Parameters:
         - cosmology: dict
           Cosmological parameters required for the SO calculation.
        """
        if getattr(self, "have_mass_profile", False):
            return
        r_units = self.radius.units
        m_units = self.mass.units
        mass_dtype = self.mass.dtype

        # add neutrinos
        if self.has_neutrinos:
            nu_m_dset = self.get_dataset("PartType6/Masses")
            nu_w_dset = self.get_dataset("PartType6/Weights")
            numass = nu_m_dset * nu_w_dset
            nu_c = self.get_dataset("PartType6/Coordinates")
            c_off = (
                self.centre.ndview
                if nu_c.units is self.centre.units
                else self.centre.to_value(nu_c.units)
            )
            pos_raw = nu_c.ndview - c_off[None, :]
            nur_raw = np.sqrt(
                pos_raw[:, 0] * pos_raw[:, 0]
                + pos_raw[:, 1] * pos_raw[:, 1]
                + pos_raw[:, 2] * pos_raw[:, 2]
            )
            nur = unyt.unyt_array(
                nur_raw,
                units=nu_c.units,
                registry=nu_c.units.registry,
                bypass_validation=True,
            )
            self.nu_mass = numass
            self.nu_radius = nur
            nu_soft = self.softening_of_parttype["PartType6"]
            self.nu_softening = unyt.unyt_array(
                np.full(nur_raw.shape, float(nu_soft.value), dtype=nur_raw.dtype),
                units=nu_soft.units,
                registry=nu_soft.units.registry,
                bypass_validation=True,
            )
            numass_raw = (
                numass.ndview if numass.units == m_units else numass.to_value(m_units)
            )
            nur_in_r = nur_raw if nu_c.units is r_units else nur.to_value(r_units)
            all_mass_raw = np.concatenate((self.mass.ndview, numass_raw))
            all_r_raw = np.concatenate((self.radius.ndview, nur_in_r))
        else:
            all_mass_raw = self.mass.ndview
            all_r_raw = self.radius.ndview

        # Sort by radius in raw NumPy
        order = np.argsort(all_r_raw)
        ordered_radius_raw = all_r_raw[order]
        cumulative_mass_raw = np.cumsum(all_mass_raw[order], dtype=np.float64).astype(
            mass_dtype
        )
        del all_mass_raw, all_r_raw

        # Add mean neutrino mass in raw NumPy
        nu_rho_units = m_units / (r_units**3)
        nu_rho = cosmology["nu_density"]
        nu_rho_val = float(
            nu_rho.value
            if nu_rho.units == nu_rho_units
            else nu_rho.to_value(nu_rho_units)
        )
        if nu_rho_val != 0.0:
            cumulative_mass_raw = cumulative_mass_raw + (
                nu_rho_val * (4.0 / 3.0) * np.pi
            ) * (ordered_radius_raw**3)

        # Determine FOF ID of object using the central non-neutrino particle without copying order
        n_non_nu = self.radius.shape[0]
        if not self.has_neutrinos:
            central_idx = int(order[0])
        else:
            central_idx = 0
            for idx_val in order:
                if idx_val < n_non_nu:
                    central_idx = int(idx_val)
                    break
        fofid_central = self.fofid_of_particle(central_idx)
        del order

        # Compute density within radius of each particle.
        # Will need to skip any at zero radius (O(log N) binary search).
        nskip = max(1, int(np.searchsorted(ordered_radius_raw, 0.0, side="right")))
        ordered_radius_raw = ordered_radius_raw[nskip:]
        cumulative_mass_raw = cumulative_mass_raw[nskip:]
        density_raw = cumulative_mass_raw / (
            (4.0 / 3.0 * np.pi) * (ordered_radius_raw**3)
        )

        self.ordered_radius = unyt.unyt_array(
            ordered_radius_raw,
            units=r_units,
            registry=r_units.registry,
            bypass_validation=True,
        )
        self.cumulative_mass = unyt.unyt_array(
            cumulative_mass_raw,
            units=m_units,
            registry=m_units.registry,
            bypass_validation=True,
        )
        self.nr_parts = len(ordered_radius_raw)
        self.density = unyt.unyt_array(
            density_raw,
            units=nu_rho_units,
            registry=r_units.registry,
            bypass_validation=True,
        )

        # figure out which particles in the list are bound to a halo that is not the
        # central halo
        self.compute_bound_masks(fofid_central)
        self.have_mass_profile = True
