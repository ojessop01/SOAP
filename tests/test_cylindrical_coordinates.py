import numpy as np
import pytest

from SOAP.property_calculation.cylindrical_coordinates import (
    build_rotation_matrix,
    calculate_cylindrical_velocities,
)

AXES = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
    [-2, 1e-9, 0],
    [1, -2, 3],
]


@pytest.mark.parametrize("z_target", AXES)
def test_build_rotation_matrix(z_target):
    """
    Check we get a valid rotation matrix for any direction of the z axis
    """
    z_target = np.array(z_target, dtype=float)
    with np.errstate(divide="raise", invalid="raise"):
        R = build_rotation_matrix(z_target)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(R), 1)
    np.testing.assert_allclose(
        R @ z_target, [0, 0, np.linalg.norm(z_target)], atol=1e-12
    )


@pytest.mark.parametrize("z_target", AXES)
def test_solid_body_rotation(z_target):
    """
    Particles rotating about the z axis should only have an azimuthal velocity
    """
    z_axis = np.array(z_target) / np.linalg.norm(z_target)
    positions = np.random.default_rng(1).normal(size=(100, 3))
    velocities = np.cross(z_axis, positions)
    radius = np.linalg.norm(velocities, axis=1)

    v_cyl = calculate_cylindrical_velocities(positions, velocities, z_axis)
    np.testing.assert_allclose(v_cyl[:, 0], 0, atol=1e-12)
    np.testing.assert_allclose(v_cyl[:, 1], radius)
    np.testing.assert_allclose(v_cyl[:, 2], 0, atol=1e-12)
