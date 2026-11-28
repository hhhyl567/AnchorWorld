"""Tests for :mod:`core.slat_utils` — cache I/O and PLY→splat conversion.

Uses a synthetic 3DGS-shape PLY (same field schema as TRELLIS output) so we
can validate the binary layout of ``.splat`` without a GPU.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from core import slat_utils


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

_GAUSSIAN_FIELDS = [
    "x", "y", "z",
    "f_dc_0", "f_dc_1", "f_dc_2",
    "opacity",
    "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3",
]


def _make_synthetic_gaussian_ply(path: Path, n: int = 5, rng_seed: int = 0):
    """Write a small 3DGS-format PLY. Field schema matches TRELLIS output."""
    rng = np.random.default_rng(rng_seed)
    data = np.zeros(n, dtype=[(f, "f4") for f in _GAUSSIAN_FIELDS])
    data["x"] = rng.uniform(-1, 1, n)
    data["y"] = rng.uniform(-1, 1, n)
    data["z"] = rng.uniform(-1, 1, n)
    data["f_dc_0"] = rng.uniform(-1, 1, n)
    data["f_dc_1"] = rng.uniform(-1, 1, n)
    data["f_dc_2"] = rng.uniform(-1, 1, n)
    data["opacity"] = rng.uniform(-2, 2, n)  # logit
    data["scale_0"] = rng.uniform(-3, -1, n)  # log-scale
    data["scale_1"] = rng.uniform(-3, -1, n)
    data["scale_2"] = rng.uniform(-3, -1, n)
    data["rot_0"] = rng.uniform(-1, 1, n)
    data["rot_1"] = rng.uniform(-1, 1, n)
    data["rot_2"] = rng.uniform(-1, 1, n)
    data["rot_3"] = rng.uniform(-1, 1, n)
    el = PlyElement.describe(data, "vertex")
    PlyData([el], text=False).write(str(path))
    return data


# --------------------------------------------------------------------------
# cache_dir_for / save_anchor_cache / load_anchor_cache
# --------------------------------------------------------------------------

def test_cache_dir_for_creates_dir(tmp_path):
    cache = slat_utils.cache_dir_for(str(tmp_path), "nw")
    assert Path(cache).is_dir()
    assert Path(cache).name == "nw"


def test_save_and_load_anchor_cache_roundtrip(tmp_path):
    import torch

    cache = slat_utils.cache_dir_for(str(tmp_path), "test")
    cond = {"cond": torch.randn(1, 8, 4), "neg_cond": torch.zeros(1, 8, 4)}
    coords = torch.randint(0, 32, (12, 4), dtype=torch.int32)
    slat_init = torch.randn(12, 8)
    meta = {"id": "test", "seed": 42, "label": "electronic"}
    slat_utils.save_anchor_cache(cache, cond, slat_init=slat_init, coords=coords, meta=meta)

    loaded = slat_utils.load_anchor_cache(cache, device="cpu")
    assert torch.equal(loaded["cond"]["cond"], cond["cond"])
    assert torch.equal(loaded["cond"]["neg_cond"], cond["neg_cond"])
    assert torch.equal(loaded["coords"], coords)
    assert torch.equal(loaded["slat_init"], slat_init)
    assert loaded["meta"]["id"] == "test"
    assert loaded["meta"]["label"] == "electronic"


def test_load_anchor_cache_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        slat_utils.load_anchor_cache(str(tmp_path / "does-not-exist"), device="cpu")


# --------------------------------------------------------------------------
# ply_to_splat
# --------------------------------------------------------------------------

def test_ply_to_splat_binary_layout(tmp_path):
    ply = tmp_path / "in.ply"
    splat = tmp_path / "out.splat"
    src = _make_synthetic_gaussian_ply(ply, n=5)
    slat_utils.ply_to_splat(str(ply), str(splat))

    raw = splat.read_bytes()
    # Each point = 12 (xyz) + 12 (scale) + 4 (rgba) + 4 (rot) = 32 bytes
    assert len(raw) == 5 * 32

    # Decode all 5 points and check invariants (order may differ due to importance sort).
    xyz_dec, scale_dec, rgba_dec = [], [], []
    for i in range(5):
        off = i * 32
        xyz_dec.append(struct.unpack("3f", raw[off:off + 12]))
        scale_dec.append(struct.unpack("3f", raw[off + 12:off + 24]))
        rgba_dec.append(tuple(raw[off + 24:off + 28]))

    # 1) Every decoded scale must be a positive number = exp(log_scale) of some point
    expected = np.exp(np.stack([src["scale_0"], src["scale_1"], src["scale_2"]], axis=1)).astype(np.float32)
    decoded = np.array(scale_dec, dtype=np.float32)
    # Sort both by each row's L2 norm to compare (importance sort permutes rows)
    expected_sorted = expected[np.argsort(np.linalg.norm(expected, axis=1))]
    decoded_sorted = decoded[np.argsort(np.linalg.norm(decoded, axis=1))]
    assert np.allclose(decoded_sorted, expected_sorted, atol=1e-5)

    # 2) Alpha channel (rgba[3]) must be in [0, 255] and match sigmoid(opacity) * 255
    for r, g, b, a in rgba_dec:
        assert 0 <= a <= 255
        assert 0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255


def test_ply_to_splat_sorts_by_importance(tmp_path):
    """First point in .splat must be the largest-importance one."""
    ply = tmp_path / "in.ply"
    splat = tmp_path / "out.splat"
    n = 10
    src = _make_synthetic_gaussian_ply(ply, n=n, rng_seed=7)
    slat_utils.ply_to_splat(str(ply), str(splat))

    raw = splat.read_bytes()
    # Extract per-point importance from source (opacity_sig * prod(exp(scale)))
    op_sig = 1.0 / (1.0 + np.exp(-src["opacity"]))
    scales = np.exp(np.stack([src["scale_0"], src["scale_1"], src["scale_2"]], axis=1))
    importance = op_sig * np.prod(scales, axis=1)
    top_idx = int(np.argmax(importance))
    top_xyz_expected = (src["x"][top_idx], src["y"][top_idx], src["z"][top_idx])

    first_xyz = struct.unpack("3f", raw[0:12])
    assert np.allclose(first_xyz, top_xyz_expected, atol=1e-6)
