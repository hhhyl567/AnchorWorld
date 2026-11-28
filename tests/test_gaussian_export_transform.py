import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from core.anchorworld.overlap_blend import transform_gaussian_vertices


def _vertices():
    dtype = [(name, "f4") for name in (
        "x", "y", "z", "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
    )]
    v = np.zeros(2, dtype=dtype)
    v["x"] = [0.2, -0.1]
    v["y"] = [0.3, 0.4]
    v["z"] = [-0.2, 0.1]
    v["scale_0"] = np.log([0.01, 0.03])
    v["scale_1"] = np.log([0.02, 0.01])
    v["scale_2"] = np.log([0.04, 0.02])
    quat = Rotation.from_euler("xyz", [[0.2, 0.4, -0.3], [0.7, -0.2, 0.5]]).as_quat()
    for i, j in enumerate((1, 2, 3, 0)):
        v[f"rot_{i}"] = quat[:, j]
    return v


def test_similarity_transform_preserves_gaussian_covariance():
    source = _vertices()
    transform = np.diag([2.0, -2.0, -2.0])
    translation = np.array([1.0, 2.0, 3.0])
    result = transform_gaussian_vertices(source, transform, translation)

    expected_xyz = np.stack([source["x"], source["y"], source["z"]], axis=1) @ transform.T + translation
    actual_xyz = np.stack([result["x"], result["y"], result["z"]], axis=1)
    np.testing.assert_allclose(actual_xyz, expected_xyz, atol=1e-6)

    source_rot = Rotation.from_quat(np.stack(
        [source[f"rot_{i}"] for i in (1, 2, 3, 0)], axis=1
    )).as_matrix()
    result_rot = Rotation.from_quat(np.stack(
        [result[f"rot_{i}"] for i in (1, 2, 3, 0)], axis=1
    )).as_matrix()
    np.testing.assert_allclose(result_rot, transform @ source_rot / 2.0, atol=1e-6)

    for i in range(3):
        np.testing.assert_allclose(result[f"scale_{i}"], source[f"scale_{i}"] + np.log(2.0), atol=1e-6)
        source_scale = np.exp(source[f"scale_{i}"])
        result_scale = np.exp(result[f"scale_{i}"])
        np.testing.assert_allclose(result_scale, 2.0 * source_scale, atol=1e-6)

    for row in range(len(source)):
        source_cov = source_rot[row] @ np.diag(np.exp([
            2.0 * source[f"scale_{i}"][row] for i in range(3)
        ])) @ source_rot[row].T
        result_cov = result_rot[row] @ np.diag(np.exp([
            2.0 * result[f"scale_{i}"][row] for i in range(3)
        ])) @ result_rot[row].T
        np.testing.assert_allclose(result_cov, transform @ source_cov @ transform.T, atol=1e-8)


def test_nonuniform_transform_is_rejected():
    with pytest.raises(ValueError, match="uniform-scale"):
        transform_gaussian_vertices(_vertices(), np.diag([1.0, 2.0, 1.0]), np.zeros(3))
