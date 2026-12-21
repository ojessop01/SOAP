import os
import subprocess
import sys

import h5py
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# This value can't be represented by a 64 bit float
LARGE_ID = 2**53 + 1


def write_eagle_files(directory):
    """
    Write a dark matter only EAGLE snapshot containing three particles, two of
    which are bound to a subhalo
    """
    ids = np.array([5, LARGE_ID, 7], dtype=np.uint64)
    nr_part = np.array([0, 3], dtype=np.int32)
    with h5py.File(f"{directory}/snap.0.hdf5", "w") as file:
        header = file.create_group("Header")
        header.attrs["NumFilesPerSnapshot"] = 1
        header.attrs["HubbleParam"] = 0.6777
        header.attrs["ExpansionFactor"] = 1.0
        header.attrs["Redshift"] = 0.0
        header.attrs["BoxSize"] = 10.0
        header.attrs["NumPart_Total"] = nr_part
        header.attrs["NumPart_Total_HighWord"] = np.zeros(2, dtype=np.int32)
        header.attrs["MassTable"] = np.array([0.0, 0.1])
        header.attrs["OmegaBaryon"] = 0.0
        header.attrs["Omega0"] = 0.307
        header.attrs["OmegaLambda"] = 0.693
        runtime = file.create_group("RuntimePars")
        for name in ["Halo", "HaloMaxPhys", "Gas", "GasMaxPhys"]:
            runtime.attrs[f"Softening{name}"] = 0.001
        for name in ["InitAbundance_Hydrogen", "InitAbundance_Helium"]:
            runtime.attrs[name] = 0.5
        for name in ["EOS_Jeans_GammaEffective", "EOS_Jeans_TempNorm_K"]:
            runtime.attrs[name] = 1.0
        # The script requires the element names, even if there are no baryons
        for ptype in ["PartType0", "PartType4"]:
            file[f"{ptype}/ElementAbundance/Hydrogen"] = np.ones(0)
        group = file.create_group("PartType1")
        group["Coordinates"] = np.array([[1.0, 1, 1], [5, 5, 5], [9, 9, 9]])
        group["Velocity"] = np.ones((3, 3), dtype=np.float32)
        group["ParticleIDs"] = ids
        for name, cgs_factor in [
            ("Coordinates", 3.08567758e24),
            ("Velocity", 1e5),
            ("ParticleIDs", 1.0),
        ]:
            attrs = group[name].attrs
            attrs["CGSConversionFactor"] = cgs_factor
            attrs["VarDescription"] = name
            attrs["aexp-scale-exponent"] = 0.0
            attrs["h-scale-exponent"] = 0.0
    with h5py.File(f"{directory}/particledata.0.hdf5", "w") as file:
        file.create_group("Header").attrs["NumFilesPerSnapshot"] = 1
        file["PartType1/ParticleIDs"] = ids[:2]
        file["PartType1/GroupNumber"] = np.array([1, 1], dtype=np.int32)
        file["PartType1/SubGroupNumber"] = np.array([0, 0], dtype=np.int32)
    with h5py.File(f"{directory}/subfind.0.hdf5", "w") as file:
        file.create_group("Header").attrs["NumFilesPerSnapshot"] = 1
        file["Subhalo/GroupNumber"] = np.array([1], dtype=np.int32)
        file["Subhalo/SubGroupNumber"] = np.array([0], dtype=np.int32)


def test_particle_ids(tmp_path):
    """
    Check the particle IDs in the converted snapshot are integers, and have the
    same values as the input snapshot
    """
    write_eagle_files(tmp_path)
    subprocess.run(
        [sys.executable, f"{REPO_ROOT}/misc/convert_eagle.py"]
        + [f"--snap-basename={tmp_path}/snap"]
        + [f"--particledata-basename={tmp_path}/particledata"]
        + [f"--subfind-basename={tmp_path}/subfind"]
        + [f"--output-basename={tmp_path}/output"]
        + [f"--membership-basename={tmp_path}/membership"]
        + ["--snap-nr=0"],
        check=True,
    )
    with h5py.File(tmp_path / "output.0.hdf5", "r") as file:
        ids = file["PartType1/ParticleIDs"][:]
        assert np.issubdtype(ids.dtype, np.integer)
        # The particles are sorted spatially
        assert np.array_equal(ids, [5, LARGE_ID, 7])
