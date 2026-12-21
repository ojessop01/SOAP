import numpy as np
import pytest
import unyt

from SOAP.property_calculation.inertia_tensors import (
    get_inertia_tensor_luminosity_weighted,
    get_projected_inertia_tensor_luminosity_weighted,
)

NR_PART = 100


@pytest.fixture(autouse=True)
def raise_floating_point_errors():
    """
    Treat floating point errors in the same way as compute_halo_properties.py
    """
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        yield


def calculate_tensors(luminosity, position, **kwargs):
    """
    Return the 3D tensor, and the projected tensor along each axis. The first
    dimension of each array is the luminosity band.
    """
    luminosity = unyt.unyt_array(luminosity, "dimensionless")
    position = unyt.unyt_array(position, "kpc")
    args = (5 * unyt.kpc,)
    tensors = [
        get_inertia_tensor_luminosity_weighted(luminosity, position, *args, **kwargs)
    ]
    for axis in range(3):
        tensors.append(
            get_projected_inertia_tensor_luminosity_weighted(
                luminosity, position, axis, *args, **kwargs
            )
        )
    nr_bands = luminosity.shape[1]
    return [tensor.value.reshape(nr_bands, -1) for tensor in tensors]


@pytest.mark.parametrize("reduced", [True, False])
@pytest.mark.parametrize("max_iterations", [1, 20])
def test_band_without_luminosity(reduced, max_iterations):
    """
    A band with no luminosity should give a tensor of zeros, and shouldn't
    affect the values for the other bands
    """
    rng = np.random.default_rng(1)
    position = rng.normal(size=(NR_PART, 3)) * np.array([3, 2, 1])
    luminosity = rng.uniform(1, 2, size=(NR_PART, 3))
    kwargs = {"reduced": reduced, "max_iterations": max_iterations}
    expected = calculate_tensors(luminosity, position, **kwargs)
    luminosity[:, 1] = 0
    tensors = calculate_tensors(luminosity, position, **kwargs)
    for tensor, tensor_expected in zip(tensors, expected):
        assert np.all(tensor[1] == 0)
        assert np.all(tensor[[0, 2]] == tensor_expected[[0, 2]])
        assert np.all(tensor[0] != 0)


def test_single_luminous_particle():
    """
    The shape is not defined if all the luminosity comes from one particle
    """
    rng = np.random.default_rng(1)
    position = rng.normal(size=(NR_PART, 3))
    position[10] = [0, 0, 1]
    luminosity = np.zeros((NR_PART, 1))
    luminosity[10] = 1
    for tensor in calculate_tensors(luminosity, position):
        assert np.all(tensor == 0)
    # The noniterative tensors don't require a shape, so should be unaffected
    tensors = calculate_tensors(luminosity, position, max_iterations=1)
    assert np.array_equal(tensors[0], [[0, 0, 1, 0, 0, 0]])
