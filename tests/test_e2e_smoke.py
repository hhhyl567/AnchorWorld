"""End-to-end synthetic smoke: 9 fake tile PLYs → blend → splat → viewer HTTP.

Exercises the whole post-morph stack (blend, splat encoding, viewer serve
mount) without needing GPU or the real TRELLIS pipeline. If this passes,
we know the tile-concat→viewer part of build_world is wired correctly.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

from core import slat_utils
from pipeline import blend_wrapper


ROOT = Path(__file__).resolve().parent.parent


def _write_tile_ply(path: Path, n: int = 15, seed: int = 0):
    """Minimal TRELLIS-shape Gaussian PLY at `path`."""
    fields = ["x", "y", "z",
              "f_dc_0", "f_dc_1", "f_dc_2",
              "opacity",
              "scale_0", "scale_1", "scale_2",
              "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.zeros(n, dtype=[(f, "f4") for f in fields])
    rng = np.random.default_rng(seed)
    data["x"] = rng.uniform(-0.1, 0.1, n)
    data["y"] = rng.uniform(-0.1, 0.1, n)
    data["z"] = rng.uniform(-0.1, 0.1, n)
    data["scale_0"] = -3.0
    data["scale_1"] = -3.0
    data["scale_2"] = -3.0
    data["rot_0"] = 1.0
    data["opacity"] = 2.0
    el = PlyElement.describe(data, "vertex")
    PlyData([el], text=False).write(str(path))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _wait_for_http(url: str, timeout_s: float = 5.0) -> None:
    """Poll `url` until it responds 200 or timeout."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.15)
    raise TimeoutError(f"viewer did not respond in {timeout_s}s: {url}")


def test_e2e_3x3_synthetic(tmp_path):
    W, H = 3, 3
    # 1) fabricate 9 tile PLYs
    for y in range(H):
        for x in range(W):
            d = tmp_path / f"{x},{y}"
            d.mkdir()
            _write_tile_ply(d / "mesh.ply", n=15, seed=x * 10 + y)

    # 2) blend to scene.ply
    scene_ply = blend_wrapper.run(str(tmp_path), (W, H), tile_span=1.0)
    assert Path(scene_ply).exists()
    v = PlyData.read(scene_ply)["vertex"]
    assert len(v) == W * H * 15

    # 3) convert to .splat and check per-point byte width
    scene_splat = scene_ply.replace(".ply", ".splat")
    slat_utils.ply_to_splat(scene_ply, scene_splat)
    raw = Path(scene_splat).read_bytes()
    assert len(raw) == W * H * 15 * 32  # 32 bytes/point

    # 4) start viewer/serve.py mounted at /asset/<tmp_path>
    port = _free_port()
    proc = subprocess.Popen([
        sys.executable, str(ROOT / "viewer" / "serve.py"),
        "--port", str(port),
        "--root", str(ROOT),
        "--asset-root", str(tmp_path),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        _wait_for_http(f"http://localhost:{port}/viewer/index.html")
        # asset must be reachable via /asset/<basename>
        asset_url = f"http://localhost:{port}/asset/gaussians_scene.splat"
        with urllib.request.urlopen(asset_url, timeout=3) as r:
            body = r.read()
        assert len(body) == W * H * 15 * 32
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_e2e_viewer_rejects_path_traversal(tmp_path):
    """Guard against `?asset=/asset/../../../etc/passwd`-style escape."""
    (tmp_path / "0,0").mkdir()
    _write_tile_ply(tmp_path / "0,0" / "mesh.ply", n=3)

    port = _free_port()
    proc = subprocess.Popen([
        sys.executable, str(ROOT / "viewer" / "serve.py"),
        "--port", str(port),
        "--root", str(ROOT),
        "--asset-root", str(tmp_path),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        _wait_for_http(f"http://localhost:{port}/viewer/index.html")
        # Try to escape the mount using .. — server should map to /dev/null
        # (which yields either 404 or empty body).
        try:
            with urllib.request.urlopen(
                f"http://localhost:{port}/asset/../../../etc/passwd", timeout=3
            ) as r:
                body = r.read()
        except urllib.error.HTTPError as e:
            body = b""
            assert e.code in (403, 404)
        # In either case must NOT return the actual /etc/passwd contents
        assert b"root:x:" not in body
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
