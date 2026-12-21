import warnings

from mpi4py import MPI
import numpy as np
import pytest
import unyt

from SOAP.core.domain_decomposition import peano_decomposition


@pytest.mark.parametrize(
    "nr_bound_part, expected_size, expected_index",
    [
        # No large halos
        ([10, 30, 20], [2, 1], None),
        # Large halos are placed in their own chunks after the other halos
        ([10, 5000, 2000, 20], [1, 1, 1, 1], None),
        # There are only large halos
        ([2000, 5000, 3000], [1, 1, 1], [1, 2, 0]),
    ],
)
def test_separate_chunks(nr_bound_part, expected_size, expected_index):
    """
    Check the number of halos in each chunk when we split the volume into two
    chunks, but also place halos with over 1000 particles in their own chunk
    """
    nr_halos = len(nr_bound_part)
    boxsize = unyt.unyt_quantity(100, "Mpc")
    cofp = np.random.default_rng(1).uniform(0, 100, size=(nr_halos, 3))
    halos = {
        "index": unyt.unyt_array(np.arange(nr_halos), "dimensionless"),
        "nr_bound_part": unyt.unyt_array(nr_bound_part, "dimensionless"),
        "cofp": unyt.unyt_array(cofp, "Mpc"),
    }
    separate_chunks = [{"n_bound_threshold": 1000, "n_halo_per_chunk": 1}]
    # Catch deprecation warning from VirgoDC
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        chunk_size = peano_decomposition(
            boxsize, halos, 2, MPI.COMM_WORLD, separate_chunks
        )
    assert np.array_equal(chunk_size, expected_size)
    assert np.array_equal(np.sort(halos["index"]), np.arange(nr_halos))
    if expected_index is not None:
        assert np.array_equal(halos["index"], expected_index)
