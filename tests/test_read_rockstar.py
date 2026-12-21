#!/bin/env python
import os
import warnings

from mpi4py import MPI
import numpy as np
import pytest
import unyt
import virgo.mpi.parallel_sort as psort

from SOAP.catalogue_readers.read_rockstar import (
    read_rockstar_groupnr,
    locate_files,
    read_group_file,
)

comm = MPI.COMM_WORLD
comm_rank = comm.Get_rank()


@pytest.mark.mpi
def test_read_rockstar_groupnr():
    """
    Read in rockstar group numbers and compute the number of particles
    in each group. This is then compared with the input catalogue as a
    sanity check on the group membershp files.
    """

    # Test with FLAMINGO data on cosma8
    test_data_dir = "/cosma8/data/dp004/dc-mcgi1/SOAP/TEST_DATA/ROCKSTAR"
    run = "L1000N0900/DMO_FIDUCIAL"
    snap_nr = 77
    basename = f"{test_data_dir}/{run}/snapshot_{snap_nr:04d}/halos_{snap_nr:04d}"
    # Skip this test if we can't find the data (too large to download)
    skip = False
    if comm_rank == 0:
        if not os.path.exists(os.path.dirname(basename)):
            skip = True
    skip = comm.bcast(skip)
    if skip:
        return

    # Catch deprecation warning from VirgoDC
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        _, ids, grnr = read_rockstar_groupnr(basename)
    del ids  # Don't need the particle IDs

    # Find maximum group number
    max_grnr = comm.allreduce(np.amax(grnr), op=MPI.MAX)
    nr_groups_from_grnr = max_grnr + 1
    if comm_rank == 0:
        print(f"Number of groups from membership files = {nr_groups_from_grnr}")

    # Discard particles in no group
    keep = grnr >= 0
    grnr = grnr[keep]

    # Compute group sizes
    nbound_from_grnr = psort.parallel_bincount(grnr, comm=comm)


def test_read_group_file_large_ids(tmp_path):
    """
    Rockstar uses 64 bit integers for the halo IDs
    """
    halo_id = 2**31 + 5
    columns = np.zeros((2, 46), dtype=np.int64)
    columns[:, [0, 1, 45]] = [[1, 2, -1], [halo_id, halo_id + 1, halo_id + 2]]
    filename = tmp_path / "parents_0000.0000.list"
    np.savetxt(filename, columns, fmt="%d")

    data = read_group_file(filename)
    assert np.array_equal(data["ID"], [1, halo_id])
    assert np.array_equal(data["DescID"], [2, halo_id + 1])
    assert np.array_equal(data["PID"], [-1, halo_id + 2])
