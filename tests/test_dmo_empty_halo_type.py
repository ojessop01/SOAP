import os
import subprocess
import sys
import tempfile

import h5py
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
def test_halo_type_without_dmo_properties(filenames):
    """
    Check we can run on a DMO simulation if there is a halo type where all the
    properties which are enabled require baryons
    """
    parameters = small_volume_parameters()
    parameters["ProjectedApertureProperties"] = {
        "properties": {"StellarMass": True},
        "variations": {"50_kpc": {"radius_in_kpc": 50.0}},
    }
    with tempfile.TemporaryDirectory() as run_dir:
        run_soap("group_membership.py", parameters, run_dir)
        args = ("--dmo", "--max-halos=2")
        run_soap("compute_halo_properties.py", parameters, run_dir, *args)
        filename = f"{run_dir}/test_output/halo_properties_0018.hdf5"
        with h5py.File(filename, "r") as file:
            assert "ProjectedAperture" not in file
            assert file["BoundSubhalo/TotalMass"].shape == (2,)
