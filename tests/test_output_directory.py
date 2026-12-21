import os
import subprocess
import sys
import tempfile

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


def check_output_directory(membership_filename, halo_filename):
    """
    Check the output files are written to the correct place. The filenames
    are relative to the directory which SOAP is run from.
    """
    with tempfile.TemporaryDirectory() as run_dir:
        parameters = small_volume_parameters()
        parameters["GroupMembership"]["filename"] = membership_filename
        parameters["HaloProperties"]["filename"] = halo_filename
        run_soap("group_membership.py", parameters, run_dir)
        run_soap(
            "compute_halo_properties.py", parameters, run_dir, "--dmo", "--max-halos=2"
        )
        for filename in [membership_filename, halo_filename]:
            assert os.path.exists(f"{run_dir}/{filename.format(snap_nr=18)}")


@helpers.requires(required_files)
def test_write_to_current_directory(filenames):
    check_output_directory("membership.hdf5", "halo_properties.hdf5")


@helpers.requires(required_files)
def test_snapshot_number_in_directory(filenames):
    check_output_directory(
        "snap_{snap_nr:04d}/membership.hdf5", "halos_{snap_nr:04d}/halo_properties.hdf5"
    )
