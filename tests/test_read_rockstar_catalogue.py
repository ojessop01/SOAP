#!/bin/env python

import warnings

from mpi4py import MPI
import numpy as np
import pytest
import unyt

from SOAP.catalogue_readers.read_rockstar import read_rockstar_catalogue

comm = MPI.COMM_WORLD
comm_rank = comm.Get_rank()

HUBBLE_PARAM = 0.5
SCALE_FACTOR = 0.5
# Comoving Mpc/h
POSITIONS = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
# Comoving kpc/h
RVIR = np.array([100, 200, 300])


def write_rockstar_output(top_dir):
    """
    Write a rockstar binary file which only contains a header, and a single
    group file. Returns the basename of the binary file.
    """
    snap_dir = top_dir / "snapshot_0000"
    snap_dir.mkdir()
    header = np.zeros(
        1,
        dtype=[
            ("magic", "u8"),
            ("snap", "i8"),
            ("chunk", "i8"),
            ("scale", "f4"),
            ("om", "f4"),
            ("ol", "f4"),
            ("h0", "f4"),
            ("other", "S208"),
        ],
    )
    header["h0"] = HUBBLE_PARAM
    header.tofile(snap_dir / "halos_0000.0.bin")

    group_dir = top_dir / "merger_tree" / "snapshot_0000"
    group_dir.mkdir(parents=True)
    columns = np.zeros((len(RVIR), 46))
    columns[:, 0] = np.arange(len(RVIR))
    columns[:, 5] = RVIR
    columns[:, 7] = 100
    columns[:, 8:11] = POSITIONS
    columns[:, 45] = -1
    np.savetxt(group_dir / "parents_0000.0000.list", columns, fmt="%d")

    return str(snap_dir / "halos_0000")


def read_catalogue(basename):
    registry = unyt.UnitRegistry()
    registry.add("swift_mpc", 3.0856775814913673e22, unyt.dimensions.length)
    registry.add("a", SCALE_FACTOR, unyt.dimensions.dimensionless)
    a_unit = unyt.Unit("a", registry=registry)
    # Catch deprecation warning from VirgoDC
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return read_rockstar_catalogue(comm, basename, a_unit, registry, None)


def test_read_rockstar_catalogue(tmp_path):
    """
    Check the positions and radii of the halos are read in correctly
    """
    halos = read_catalogue(write_rockstar_output(tmp_path))
    comoving_mpc = unyt.Unit("a*swift_mpc", registry=halos["cofp"].units.registry)
    np.testing.assert_allclose(
        halos["cofp"].to_value(comoving_mpc), POSITIONS / HUBBLE_PARAM
    )
    np.testing.assert_allclose(
        halos["search_radius"].to_value(comoving_mpc), RVIR / HUBBLE_PARAM / 1000
    )


@pytest.mark.mpi
def test_ranks_have_same_dtype(tmp_path):
    """
    There is a single group file, so most ranks don't read any halos. The
    arrays on those ranks need the same dtype as the ones which hold halos,
    otherwise they are corrupted when the halos are repartitioned.
    """
    basename = None
    if comm_rank == 0:
        basename = write_rockstar_output(tmp_path)
    halos = read_catalogue(comm.bcast(basename))
    for name in halos:
        dtypes = comm.allgather(halos[name].dtype.str)
        assert len(set(dtypes)) == 1, f"{name}: {dtypes}"


# Run the MPI test with:
# mpirun -np 4 pytest -m mpi --with-mpi tests/test_read_rockstar_catalogue.py
