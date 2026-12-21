import numpy as np
import pytest
import unyt

from SOAP.particle_filter.recently_heated_gas_filter import RecentlyHeatedGasFilter

from dummy_halo_generator import DummyHaloGenerator


@pytest.mark.parametrize("redshift", [0, 10, 127])
def test_recent_feedback_limit(redshift):
    """
    Check gas heated at the time of the snapshot is always flagged as recently
    heated. The universe is less than 15 Myr old at z=127, so there we expect
    any particle which has been heated to be flagged.
    """
    cellgrid = DummyHaloGenerator(0).get_cell_grid()
    cellgrid.cosmology["Redshift"] = redshift
    gas_filter = RecentlyHeatedGasFilter(cellgrid, 15 * unyt.Myr, False, True)

    a_now = 1 / (1 + redshift)
    last_heated = unyt.unyt_array([-1, 1e-3, 0.99 * a_now, a_now], "dimensionless")
    temperature = unyt.unyt_array(1e7 * np.ones(4), "K")
    is_recent = gas_filter.is_recently_heated(last_heated, temperature)
    assert np.array_equal(is_recent, [False, redshift == 127, redshift != 0, True])
