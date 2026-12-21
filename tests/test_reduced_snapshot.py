import os
import subprocess
import sys
import tempfile

import h5py
import numpy as np
import yaml

import helpers

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

required_files = [
    "swift_output/fof_output_0018.hdf5",
    "swift_output/snap_0018.hdf5",
    "HBT_output/018/SubSnap_018.0.hdf5",
]


def run_soap(script, parameters, run_dir, *args):
    """
    Run one of the SOAP scripts on the small volume from the directory run_dir
    """
    with open(f"{run_dir}/parameters.yml", "w") as file:
        yaml.safe_dump(parameters, file)
    subprocess.run(
        [sys.executable, f"{REPO_ROOT}/SOAP/{script}"]
        + ["--sim-name=DM_test", "--snap-nr=18", *args, "parameters.yml"],
        cwd=run_dir,
        check=True,
    )


def small_volume_parameters():
    with open(f"{REPO_ROOT}/tests/small_volume.yml", "r") as file:
        parameters = yaml.safe_load(file)
    parameters["Parameters"]["sim_dir"] = os.path.abspath(helpers.test_data_dir)
    return parameters


@helpers.requires(required_files)
def test_reduced_snapshot_flag(filenames):
    """
    Check we can flag which halos are in the reduced snapshot when none of the
    halos pass the filter for the SO which is used to define their mass
    """
    parameters = small_volume_parameters()
    parameters["calculations"]["reduced_snapshots"] = {
        "halos_per_bin": 3,
        "halo_bin_size_dex": 0.5,
        "min_halo_mass": 1e11,
    }
    with tempfile.TemporaryDirectory() as run_dir:
        run_soap("group_membership.py", parameters, run_dir)
        for min_particles in [100, 1000000]:
            parameters["filters"] = {
                "general": {
                    "limit": min_particles,
                    "properties": ["BoundSubhalo/NumberOfDarkMatterParticles"],
                }
            }
            parameters["SOProperties"]["variations"]["200_crit"]["filter"] = "general"
            args = ("--dmo", "--max-halos=20")
            run_soap("compute_halo_properties.py", parameters, run_dir, *args)
            filename = f"{run_dir}/test_output/halo_properties_0018.hdf5"
            with h5py.File(filename, "r") as file:
                mass = file["SO/200_crit/TotalMass"][:]
                included = file["SOAP/IncludedInReducedSnapshot"][:]
            os.remove(filename)
            assert np.any(mass > 0) == (min_particles == 100)
            assert np.any(included) == (min_particles == 100)
            assert np.all(mass[included == 1] > 0)
