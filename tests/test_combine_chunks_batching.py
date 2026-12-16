from mpi4py import MPI
import numpy as np
import pytest
import unyt
import virgo.mpi.parallel_sort as psort

from SOAP.core.combine_chunks import fetch_elements_batched


@pytest.mark.mpi
def test_fetch_elements_batched_exact_match():
    """
    Verify that fetch_elements_batched matches per-column psort.fetch_elements
    bit-for-bit across mixed dtypes, shapes, empty ranks, and unyt arrays.
    """
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    rng = np.random.default_rng(1000 + rank)

    # Deliberately test uneven local counts including an empty rank (when size > 1)
    if size > 1 and rank == size - 1:
        n_local = 0
    else:
        n_local = 200 + 37 * rank

    n_total = comm.allreduce(n_local)

    # Generate a distributed permutation order (including an empty output rank if size > 2)
    if rank == 0:
        global_order = np.random.default_rng(77).permutation(n_total).astype(np.int64)
        splits = np.array_split(global_order, size - 1 if size > 2 else size)
        if size > 2:
            splits.append(np.empty(0, dtype=np.int64))
    else:
        splits = None
    order = comm.scatter(splits, root=0)

    specs = [
        ("f32_scalar_a", (), np.float32, None),
        ("f32_vec3", (3,), np.float32, unyt.Mpc),
        ("f32_tensor6", (6,), np.float32, None),
        ("f32_bands9", (9,), np.float32, None),
        ("f32_mat3x3", (3, 3), np.float32, None),
        ("f64_scalar", (), np.float64, unyt.Msun),
        ("f64_vec3", (3,), np.float64, None),
        ("i64_id_a", (), np.int64, None),
        ("i64_id_b", (), np.int64, None),
        ("u32_count_a", (), np.uint32, None),
        ("u32_count_b", (2,), np.uint32, None),
        ("bool_flag", (), np.bool_, None),
    ]

    data_ref = {}
    data_opt = {}
    for name, trailing, dtype, unit in specs:
        shape = (n_local,) + trailing
        if dtype == np.bool_:
            arr = rng.integers(0, 2, size=shape, dtype=np.bool_)
        elif np.issubdtype(dtype, np.integer):
            arr = rng.integers(0, 10000, size=shape, dtype=dtype)
        else:
            arr = rng.normal(size=shape).astype(dtype)
        if unit is not None:
            arr = unyt.unyt_array(arr, units=unit)
        data_ref[name] = arr.copy()
        data_opt[name] = arr.copy()

    names = [s[0] for s in specs]

    for name in names:
        data_ref[name] = psort.fetch_elements(data_ref[name], order, comm=comm)

    # Use small max_cols_per_shuffle to exercise multi-subbatch splitting
    fetch_elements_batched(data_opt, names, order, comm=comm, max_cols_per_shuffle=8)

    for name in names:
        ref = data_ref[name]
        opt = data_opt[name]
        assert opt.shape == ref.shape, f"Shape mismatch on {name}"
        assert opt.dtype == ref.dtype, f"Dtype mismatch on {name}"
        if hasattr(ref, "units"):
            assert hasattr(opt, "units") and opt.units == ref.units
            np.testing.assert_array_equal(opt.value, ref.value)
        else:
            np.testing.assert_array_equal(opt, ref)
