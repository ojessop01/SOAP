"""Regression tests for SOAP/compression/ bug fixes."""

import h5py
import numpy as np

from SOAP.compression import (
    compress_soap_catalogue,
    create_empty_SOAP_catalogue,
    extract_filters,
    make_virtual_snapshot,
)


def test_h5visiter_get_total_size_yottabyte_no_nameerror():
    # H5visiter.get_total_size() previously referenced undefined variable `num`
    # when totsize >= 1024**8.
    v = compress_soap_catalogue.H5visiter()
    v.totsize = 2.0 * (1024.0**8)
    assert v.get_total_size() == "2.0YB"


def test_compress_dataset_empty_dataset_succeeds(tmp_path):
    # Empty datasets cannot be chunked/compressed in HDF5 and previously crashed.
    in_fn = tmp_path / "in.hdf5"
    out_fn = tmp_path / "out.hdf5"
    with h5py.File(in_fn, "w") as f:
        g = f.create_group("BoundSubhalo")
        d = g.create_dataset("Empty", shape=(0,), dtype=np.float32)
        d.attrs["Lossy compression filter"] = "None"
        d.attrs["Is Compressed"] = False

    compress_soap_catalogue.compress_dataset(
        str(in_fn), str(out_fn), "BoundSubhalo/Empty"
    )
    with h5py.File(out_fn, "r") as f:
        assert f["data"].shape == (0,)


def test_create_lossy_dataset_empty_shape_succeeds(tmp_path):
    # create_lossy_dataset previously tried to set chunking on shape=(0,).
    out_fn = tmp_path / "lossy.hdf5"
    with h5py.File(out_fn, "w") as f:
        compress_soap_catalogue.create_lossy_dataset(f, "Empty", (0,), "FMantissa9")
        assert f["Empty"].shape == (0,)


def test_create_empty_soap_catalogue_preserves_metadata_and_uses_snapfile(tmp_path):
    # H5copier previously referenced global `snapfile` instead of `self.snapfile`
    # and truncated Cells/Centres, Cells/Files/Subhalos, and NamedColumns to length 0.
    in_fn = tmp_path / "soap_in.hdf5"
    snap_fn = tmp_path / "snap.hdf5"
    out_fn = tmp_path / "soap_out.hdf5"

    with h5py.File(snap_fn, "w") as f:
        c = f.create_group("Cosmology")
        c.attrs["Redshift"] = np.array([2.5])
        c.attrs["Scale-factor"] = np.array([1.0 / 3.5])

    with h5py.File(in_fn, "w") as f:
        h = f.create_group("Header")
        h.attrs["NumSubhalos_ThisFile"] = np.array([3], dtype=np.int32)
        h.attrs["NumSubhalos_Total"] = np.array([3], dtype=np.int32)
        h.attrs["Redshift"] = np.array([0.0])
        h.attrs["Scale-factor"] = np.array([1.0])
        f.create_group("Cells/Counts").create_dataset(
            "Subhalos", data=np.array([2, 1], dtype=np.int64)
        )
        f["Cells"].create_dataset("Centres", data=np.zeros((2, 3), dtype=np.float64))
        f.create_group("Cells/Files").create_dataset(
            "Subhalos", data=np.array([0, 0], dtype=np.int32)
        )
        f.create_group("SubgridScheme/NamedColumns").create_dataset(
            "ElementMassFractions", data=np.array([b"H", b"He"])
        )
        f.create_group("BoundSubhalo").create_dataset(
            "TotalMass", data=np.ones(3, dtype=np.float32)
        )

    with (
        h5py.File(in_fn, "r") as ifile,
        h5py.File(out_fn, "w") as ofile,
        h5py.File(snap_fn, "r") as sfile,
    ):
        copier = create_empty_SOAP_catalogue.H5copier(ifile, sfile, ofile, 0)
        ifile.visititems(copier)

    with h5py.File(out_fn, "r") as f:
        assert np.isclose(f["Header"].attrs["Redshift"][0], 2.5)
        assert f["Cells/Centres"].shape == (2, 3)
        assert f["Cells/Files/Subhalos"].shape == (2,)
        assert f["SubgridScheme/NamedColumns/ElementMassFractions"].shape == (2,)
        assert f["BoundSubhalo/TotalMass"].shape == (0,)


def test_extract_filters_skips_missing_parttypes(tmp_path):
    # extract_filters previously raised KeyError on DMO snapshots lacking PartType0/4/5.
    fn = tmp_path / "dmo.hdf5"
    with h5py.File(fn, "w") as f:
        g = f.create_group("PartType1")
        d = g.create_dataset("Masses", data=np.ones(2, dtype=np.float32))
        d.attrs["Lossy compression filter"] = np.bytes_(b"None")

    filters = extract_filters.extract_filters(str(fn))
    assert filters == {}


def test_update_vds_paths_preserves_fillvalue(tmp_path):
    # update_vds_paths previously lost the original fillvalue and reset it to 0.
    src_fn = tmp_path / "src.hdf5"
    vds_fn = tmp_path / "vds.hdf5"
    with h5py.File(src_fn, "w") as f:
        f.create_dataset("d", data=np.array([1, 2], dtype=np.int32))
    with h5py.File(vds_fn, "w") as f:
        layout = h5py.VirtualLayout(shape=(4,), dtype=np.int32)
        layout[0:2] = h5py.VirtualSource(str(src_fn), "d", shape=(2,))
        f.create_virtual_dataset("d", layout, fillvalue=-999)

    with h5py.File(vds_fn, "r+") as f:
        make_virtual_snapshot.update_vds_paths(f["d"], lambda p: p)
        assert f["d"].fillvalue == -999
        np.testing.assert_array_equal(f["d"][:], [1, 2, -999, -999])


def test_make_virtual_snapshot_single_file_sets_virtual_and_named_columns(tmp_path):
    # Single-file snapshots previously omitted Header.attrs["Virtual"] = [1] and
    # crashed with KeyError when auxiliary files had SubgridScheme/NamedColumns
    # absent from the base snapshot.
    snap_fn = tmp_path / "snap.hdf5"
    aux_fn = tmp_path / "aux.hdf5"
    out_fn = tmp_path / "virt.hdf5"

    with h5py.File(snap_fn, "w") as f:
        h = f.create_group("Header")
        h.attrs["NumFilesPerSnapshot"] = np.array([1])
        h.attrs["NumPart_Total"] = np.array([2, 0, 0, 0, 0, 0, 0])
        h.attrs["NumPart_Total_HighWord"] = np.zeros(7, dtype=np.int64)
        h.attrs["Virtual"] = np.array([0])
        f.create_group("PartType0").create_dataset("Masses", data=np.ones(2))

    with h5py.File(aux_fn, "w") as f:
        h = f.create_group("Header")
        h.attrs["NumFilesPerSnapshot"] = np.array([1])
        h.attrs["NumPart_Total"] = np.array([2, 0, 0, 0, 0, 0, 0])
        h.attrs["NumPart_Total_HighWord"] = np.zeros(7, dtype=np.int64)
        f.create_group("PartType0").create_dataset("Extra", data=np.ones((2, 2)))
        f.create_group("SubgridScheme/NamedColumns").create_dataset(
            "Extra", data=np.array([b"A", b"B"])
        )

    make_virtual_snapshot.make_virtual_snapshot(
        str(snap_fn),
        [str(aux_fn)],
        str(out_fn),
        absolute_paths=True,
    )
    with h5py.File(out_fn, "r") as f:
        assert f["Header"].attrs["Virtual"][0] == 1
        assert "SubgridScheme/NamedColumns/Extra" in f


def test_make_virtual_snapshot_preserves_relative_subdir_paths(tmp_path):
    # Relative VDS paths with subdirectories (e.g. sub/chunk.0.hdf5) were
    # previously stripped by os.path.basename, breaking the resulting virtual file.
    snap_dir = tmp_path / "snaps"
    sub_dir = snap_dir / "sub"
    out_dir = tmp_path / "out"
    sub_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    chunk_fn = sub_dir / "chunk.0.hdf5"
    with h5py.File(chunk_fn, "w") as f:
        f.create_group("PartType0").create_dataset(
            "Masses", data=np.array([3.0, 4.0], dtype=np.float32)
        )

    virt_in = snap_dir / "snap.hdf5"
    with h5py.File(virt_in, "w") as f:
        h = f.create_group("Header")
        h.attrs["NumFilesPerSnapshot"] = np.array([1])
        h.attrs["NumPart_Total"] = np.array([2, 0, 0, 0, 0, 0, 0])
        h.attrs["NumPart_Total_HighWord"] = np.zeros(7, dtype=np.int64)
        h.attrs["Virtual"] = np.array([1])
        layout = h5py.VirtualLayout(shape=(2,), dtype=np.float32)
        layout[:] = h5py.VirtualSource(
            "sub/chunk.0.hdf5", "PartType0/Masses", shape=(2,)
        )
        f.create_group("PartType0").create_virtual_dataset("Masses", layout)

    virt_out = out_dir / "snap_virt.hdf5"
    make_virtual_snapshot.make_virtual_snapshot(
        str(virt_in),
        [],
        str(virt_out),
        absolute_paths=False,
    )
    with h5py.File(virt_out, "r") as f:
        np.testing.assert_allclose(f["PartType0/Masses"][:], [3.0, 4.0])
