import warnings

import h5py
from mpi4py import MPI
import numpy as np
import pytest
import unyt

from SOAP.catalogue_readers.read_vr import read_vr_catalogue

HUBBLE_PARAM = 0.5
SCALE_FACTOR = 0.25
# In units of 100 kpc
POSITION = 20.0
R_SIZE = 3.0


def write_vr_output(basename, comoving):
    """
    Write the files required to read a VR catalogue containing a single halo
    """
    with h5py.File(f"{basename}.properties.0", "w") as file:
        file["Num_of_files"] = [1]
        for name in ["Xcmbp", "Ycmbp", "Zcmbp", "Xc", "Yc", "Zc"]:
            file[name] = [POSITION]
        file["R_size"] = [R_SIZE]
        file["Structuretype"] = [10]
        file["ID"] = [1]
        file["hostHaloID"] = [-1]
        file["numSubStruct"] = [0]
        units = file.create_group("UnitInfo")
        units.attrs["Comoving_or_Physical"] = str(int(comoving))
        units.attrs["Length_unit_to_kpc"] = "100.0"
        file.create_group("SimulationInfo").attrs["h_val"] = str(HUBBLE_PARAM)
    with h5py.File(f"{basename}.catalog_groups.0", "w") as file:
        file["Num_of_files"] = [1]
        file["Num_of_groups"] = [1]
        file["Offset"] = [0]
        file["Offset_unbound"] = [0]
        file["Group_Size"] = [30]
        file["Parent_halo_ID"] = [-1]
    for name, nr_part in [("", 20), (".unbound", 10)]:
        with h5py.File(f"{basename}.catalog_particles{name}.0", "w") as file:
            file["Num_of_files"] = [1]
            file["Num_of_particles_in_groups"] = [nr_part]


@pytest.mark.parametrize("comoving", [True, False])
def test_vr_length_units(tmp_path, comoving):
    """
    VR lengths are either in comoving units with a factor of 1/h, or in
    physical units without a factor of h. Check both are converted correctly.
    """
    basename = str(tmp_path / "vr_0000")
    write_vr_output(basename, comoving)

    registry = unyt.UnitRegistry()
    registry.add("swift_mpc", 3.0856775814913673e22, unyt.dimensions.length)
    registry.add("swift_msun", 1.98841e30, unyt.dimensions.mass)
    registry.add("a", SCALE_FACTOR, unyt.dimensions.dimensionless)
    a_unit = unyt.Unit("a", registry=registry)
    comoving_mpc = unyt.Unit("a*swift_mpc", registry=registry)
    # Catch deprecation warning from VirgoDC
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        halos = read_vr_catalogue(
            MPI.COMM_WORLD, basename, a_unit, registry, 1000 * comoving_mpc
        )

    factor = 0.1 / HUBBLE_PARAM if comoving else 0.1 / SCALE_FACTOR
    np.testing.assert_allclose(
        halos["cofp"].to_value(comoving_mpc), [3 * [POSITION * factor]]
    )
    np.testing.assert_allclose(
        halos["search_radius"].to_value(comoving_mpc), [1.01 * R_SIZE * factor]
    )
