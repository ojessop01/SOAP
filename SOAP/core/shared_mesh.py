#!/bin/env python

import math
import numpy as np
from mpi4py import MPI
import unyt
import virgo.mpi.parallel_sort as ps

from SOAP.core import shared_array


class SharedMesh:
    def __init__(self, comm, pos, resolution):
        """
        Build a mesh in shared memory which can be used to find
        particles in a particular region. Input is assumed to
        already be wrapped so we don't need to consider the periodic
        boundary.

        Input positions are stored in a SharedArray instance. Setting
        up the mesh is a collective operation over communicator comm.
        """

        comm_rank = comm.Get_rank()

        # Catch the case where there are zero particles on any rank
        if pos.full.shape[0] == 0:
            self.empty = True
            return
        else:
            self.empty = False

        # Strip unyt once so mesh construction and queries run in raw NumPy.
        units = getattr(pos.full, "units", None)
        pos_local_raw = np.asarray(
            pos.local.ndview if hasattr(pos.local, "ndview") else pos.local
        )
        pos_full_raw = np.asarray(
            pos.full.ndview if hasattr(pos.full, "ndview") else pos.full
        )
        pos_dtype = pos_local_raw.dtype

        # First, we need to establish a bounding box for the particles.
        # Some ranks might have no particles.
        if pos_local_raw.shape[0] > 0:
            pos_min_local = np.ascontiguousarray(
                np.amin(pos_local_raw, axis=0), dtype=pos_dtype
            )
            pos_max_local = np.ascontiguousarray(
                np.amax(pos_local_raw, axis=0), dtype=pos_dtype
            )
        else:
            finfo = np.finfo(pos_dtype)
            pos_min_local = np.full((3,), finfo.max, dtype=pos_dtype)
            pos_max_local = np.full((3,), finfo.min, dtype=pos_dtype)

        # Evaluate the minimum and maximum coordinates across ranks with an allreduce.
        pos_min_raw = np.empty((3,), dtype=pos_dtype)
        comm.Allreduce(pos_min_local, pos_min_raw, op=MPI.MIN)
        pos_max_raw = np.empty((3,), dtype=pos_dtype)
        comm.Allreduce(pos_max_local, pos_max_raw, op=MPI.MAX)

        # If all particles are at the same coordinates (e.g. if only one
        # particle exists), impose an arbitrary non-zero cell size.
        for i in range(3):
            if pos_min_raw[i] == pos_max_raw[i]:
                pos_max_raw[i] = pos_min_raw[i] + 1.0
        assert np.all(pos_local_raw >= pos_min_raw)
        assert np.all(pos_local_raw <= pos_max_raw)
        assert np.all(pos_max_raw > pos_min_raw)

        # Determine the cell size
        self.resolution = int(resolution)
        nr_cells = self.resolution**3
        pos_min_f64 = pos_min_raw.astype(np.float64)
        pos_max_f64 = pos_max_raw.astype(np.float64)
        cell_size_f64 = (pos_max_f64 - pos_min_f64) / self.resolution
        inv_cell_size_f64 = 1.0 / cell_size_f64

        if units is not None:
            self.pos_min = unyt.unyt_array(pos_min_raw, units=units)
            self.pos_max = unyt.unyt_array(pos_max_raw, units=units)
            self.cell_size = unyt.unyt_array(cell_size_f64, units=units)
        else:
            self.pos_min = pos_min_raw
            self.pos_max = pos_max_raw
            self.cell_size = cell_size_f64

        self._units = units
        self._pos_full_raw = pos_full_raw
        self._pos_min_raw = pos_min_f64
        self._pos_max_raw = pos_max_f64
        self._cell_size_raw = cell_size_f64
        self._inv_cell_size_raw = inv_cell_size_f64
        # Conservative cell padding for AABB pruning / fast-accept against FP rounding
        rel_eps = 1e-6 if pos_dtype == np.float32 else 1e-12
        self._cell_eps = rel_eps * cell_size_f64

        # Determine which cell each particle in the local part of pos belongs to
        res = self.resolution
        if pos_local_raw.shape[0] > 0:
            cx = np.floor(
                (pos_local_raw[:, 0] - pos_min_f64[0]) * inv_cell_size_f64[0]
            ).astype(np.int32)
            cy = np.floor(
                (pos_local_raw[:, 1] - pos_min_f64[1]) * inv_cell_size_f64[1]
            ).astype(np.int32)
            cz = np.floor(
                (pos_local_raw[:, 2] - pos_min_f64[2]) * inv_cell_size_f64[2]
            ).astype(np.int32)
            np.clip(cx, 0, res - 1, out=cx)
            np.clip(cy, 0, res - 1, out=cy)
            np.clip(cz, 0, res - 1, out=cz)
            cell_idx = cx + res * (cy + res * cz)
        else:
            cell_idx = np.empty(0, dtype=np.int32)

        # Count local particles per cell
        local_count = np.bincount(cell_idx, minlength=nr_cells)
        # Allocate a shared array to store the global count
        shape = (nr_cells,) if comm_rank == 0 else (0,)
        self.cell_count = shared_array.SharedArray(shape, local_count.dtype, comm)
        # Accumulate local counts to the shared array
        if comm_rank == 0:
            global_count = np.empty_like(local_count)
        else:
            global_count = None
        comm.Reduce(local_count, global_count, op=MPI.SUM, root=0)
        if comm_rank == 0:
            self.cell_count.full.ndview[:] = global_count
        comm.barrier()
        self.cell_count.sync()

        # Compute offset to each cell
        self.cell_offset = shared_array.SharedArray(shape, local_count.dtype, comm)
        if comm_rank == 0:
            self.cell_offset.full.ndview[0] = 0
            if len(self.cell_offset.full) > 1:
                self.cell_offset.full.ndview[1:] = np.cumsum(
                    self.cell_count.full.ndview[:-1]
                )
        comm.barrier()
        self.cell_offset.sync()

        # Compute sorting index to put particles in order of cell
        sort_idx_local = ps.parallel_sort(cell_idx, comm=comm, return_index=True)
        del cell_idx

        # Merge local sorting indexes into a single shared array
        self.sort_idx = shared_array.SharedArray(
            sort_idx_local.shape, sort_idx_local.dtype, comm
        )
        self.sort_idx.local.ndview[:] = sort_idx_local
        comm.barrier()
        self.sort_idx.sync()

        # Store cell-sorted coordinates in shared memory so radius queries slice
        # contiguous per-cell coordinates instead of performing random gathers.
        self.sorted_pos = shared_array.SharedArray(
            (sort_idx_local.shape[0], 3), pos_dtype, comm, units=units
        )
        if sort_idx_local.shape[0] > 0:
            self.sorted_pos.local.ndview[:] = pos_full_raw[sort_idx_local, :]
        comm.barrier()
        self.sorted_pos.sync()

        self._cell_count_raw = self.cell_count.full.ndview
        self._cell_offset_raw = self.cell_offset.full.ndview
        self._sort_idx_raw = self.sort_idx.full.ndview
        self._sorted_pos_raw = self.sorted_pos.full.ndview

    def free(self):
        if not (self.empty):
            self.cell_count.free()
            self.cell_offset.free()
            self.sort_idx.free()
            self.sorted_pos.free()

    def query_radius_periodic(self, centre, radius, pos, boxsize):
        """
        Return indexes of particles which are in a sphere defined by
        centre and radius. pos should be the coordinates used to build
        the mesh. This can be called independently on different MPI ranks
        since it only reads the shared data.

        This version takes the periodic boundary into account in the sense
        that it will return a particle's index if any periodic copy of that
        particle is in the specified region.
        """

        # If there are no particles on any rank, we have nothing to do
        if self.empty:
            return np.ndarray(0, dtype=int)

        units = self._units
        if units is not None:
            c_val = centre.value if centre.units is units else centre.to_value(units)
            r_val = float(
                radius.value if radius.units is units else radius.to_value(units)
            )
            L_val = float(
                boxsize.value if boxsize.units is units else boxsize.to_value(units)
            )
        else:
            c_val = np.asarray(centre, dtype=np.float64)
            r_val = float(radius)
            L_val = float(boxsize)

        if r_val < 0.0:
            return np.ndarray(0, dtype=int)

        c0 = float(c_val[0])
        c1 = float(c_val[1])
        c2 = float(c_val[2])
        centres = (c0, c1, c2)
        r2_max = r_val * r_val
        half_L = 0.5 * L_val
        inv_L = 1.0 / L_val

        res = self.resolution
        res2 = res * res
        pos_min = self._pos_min_raw
        pos_max = self._pos_max_raw
        cell_size = self._cell_size_raw
        inv_cell_size = self._inv_cell_size_raw
        cell_eps = self._cell_eps

        # For each axis, collect active cell indices along with:
        #   (cell_idx, d_min2, d_max2, single_shifted_centre_or_None)
        # where d_min2 / d_max2 bound the squared periodic distance along that axis
        # from any point in the cell to centre, and single_shifted_centre_or_None is
        # the unique periodic copy of centre within r_val of the cell (avoiding
        # periodic wrapping inside the particle loop when unambiguous).
        axis_cells = []
        for dim in (0, 1, 2):
            c = centres[dim]
            pmin = pos_min[dim]
            pmax = pos_max[dim]
            cs = cell_size[dim]
            inv_cs = inv_cell_size[dim]
            eps = cell_eps[dim]
            r_pad = r_val + eps

            # Compute the range of periodic integer shifts that can overlap [pmin, pmax]
            min_copy = math.floor((pmin - c - r_pad) * inv_L)
            max_copy = math.ceil((pmax - c + r_pad) * inv_L)

            # Collect overlapping periodic copies of centre along this axis
            copies = []
            seen = set()
            for copy_nr in range(min_copy, max_copy + 1):
                ck = c + copy_nr * L_val
                if ck + r_pad < pmin or ck - r_pad > pmax:
                    continue
                copies.append(ck)
                # Map the clipped search interval [ck - r_pad, ck + r_pad] onto cell indices
                lo_coord = pmin if ck - r_pad < pmin else ck - r_pad
                hi_coord = pmax if ck + r_pad > pmax else ck + r_pad
                lo_idx = math.floor((lo_coord - pmin) * inv_cs)
                hi_idx = math.floor((hi_coord - pmin) * inv_cs)
                if lo_idx < 0:
                    lo_idx = 0
                if hi_idx >= res:
                    hi_idx = res - 1
                if lo_idx <= hi_idx:
                    seen.update(range(lo_idx, hi_idx + 1))

            if not seen:
                return np.ndarray(0, dtype=int)

            # For each candidate cell along this axis, compute min/max periodic distance bounds
            dim_entries = []
            for cell_i in sorted(seen):
                x_lo = pmin + cell_i * cs - eps
                x_hi = (pmax if cell_i == res - 1 else pmin + (cell_i + 1) * cs) + eps
                best_dmin = float("inf")
                best_dmax = float("inf")
                n_close = 0
                close_ck = None
                for ck in copies:
                    if ck < x_lo:
                        dmin = x_lo - ck
                        dmax = x_hi - ck
                    elif ck > x_hi:
                        dmin = ck - x_hi
                        dmax = ck - x_lo
                    else:
                        dmin = 0.0
                        d1 = ck - x_lo
                        d2 = x_hi - ck
                        dmax = d1 if d1 >= d2 else d2
                    if dmin < best_dmin:
                        best_dmin = dmin
                    if dmax < best_dmax:
                        best_dmax = dmax
                    if dmin <= r_pad:
                        n_close += 1
                        close_ck = ck
                if best_dmin <= r_pad:
                    dim_entries.append(
                        (
                            cell_i,
                            best_dmin * best_dmin,
                            best_dmax * best_dmax,
                            close_ck if n_close == 1 else None,
                        )
                    )

            if not dim_entries:
                return np.ndarray(0, dtype=int)
            axis_cells.append(dim_entries)

        cell_count = self._cell_count_raw
        cell_offset = self._cell_offset_raw
        sort_idx = self._sort_idx_raw
        pos_full_raw = np.asarray(
            pos.full.ndview if hasattr(pos.full, "ndview") else pos.full
        )
        use_sorted_pos = pos_full_raw is self._pos_full_raw
        sorted_pos = self._sorted_pos_raw

        # Get the indexes of particles in the required cells
        idx = []
        z_cells, y_cells, x_cells = axis_cells[2], axis_cells[1], axis_cells[0]
        for k, dmin2_z, dmax2_z, cz in z_cells:
            base_k = res2 * k
            for j, dmin2_y, dmax2_y, cy in y_cells:
                dmin2_yz = dmin2_z + dmin2_y
                if dmin2_yz > r2_max:
                    continue
                dmax2_yz = dmax2_z + dmax2_y
                base_jk = base_k + res * j
                for i, dmin2_x, dmax2_x, cx in x_cells:
                    # AABB rejection: skip cells whose closest corner lies outside the sphere
                    if dmin2_yz + dmin2_x > r2_max:
                        continue
                    cell_nr = base_jk + i
                    count = cell_count[cell_nr]
                    if count == 0:
                        continue
                    start = cell_offset[cell_nr]
                    end = start + count
                    idx_in_cell = sort_idx[start:end]

                    # Strictly-inside fast accept: every particle in this cell is within radius
                    if dmax2_yz + dmax2_x <= r2_max:
                        idx.append(idx_in_cell)
                        continue

                    # Use contiguous cell-sorted coordinates when querying the same array used to build the mesh
                    if use_sorted_pos:
                        cell_pos = sorted_pos[start:end]
                    else:
                        cell_pos = pos_full_raw[idx_in_cell, :]

                    # If a single periodic copy overlaps this cell on all 3 axes, subtract it directly;
                    # otherwise fall back to per-particle periodic wrapping.
                    if cx is not None and cy is not None and cz is not None:
                        dx = cell_pos[:, 0] - np.float64(cx)
                        dy = cell_pos[:, 1] - np.float64(cy)
                        dz = cell_pos[:, 2] - np.float64(cz)
                    else:
                        dx = cell_pos[:, 0] - np.float64(c0)
                        dx[dx > half_L] -= L_val
                        dx[dx < -half_L] += L_val
                        dy = cell_pos[:, 1] - np.float64(c1)
                        dy[dy > half_L] -= L_val
                        dy[dy < -half_L] += L_val
                        dz = cell_pos[:, 2] - np.float64(c2)
                        dz[dz > half_L] -= L_val
                        dz[dz < -half_L] += L_val

                    r2 = dx * dx + dy * dy + dz * dz
                    keep = r2 <= r2_max
                    if np.any(keep):
                        idx.append(idx_in_cell[keep])

        # Return a single array of indexes
        n_chunks = len(idx)
        if n_chunks > 1:
            return np.concatenate(idx)
        elif n_chunks == 1:
            out = idx[0]
            return out.copy() if out.base is sort_idx.base else out
        else:
            return np.ndarray(0, dtype=int)
