#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation

TRANSFORM = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("target", type=Path)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()
    if not np.isfinite(args.scale) or args.scale <= 0:
        raise ValueError("scale must be a positive finite number")
    ply = PlyData.read(str(args.source))
    vertex = ply["vertex"].data
    names = vertex.dtype.names
    output = np.empty(len(vertex), dtype=[(name, "f4") for name in names])
    for name in names:
        output[name] = vertex[name]
    xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float64)
    xyz = (xyz * args.scale) @ TRANSFORM.T
    output["x"], output["y"], output["z"] = xyz.T.astype(np.float32)
    if args.scale != 1.0:
        for name in names:
            if name.startswith("scale_"):
                output[name] = vertex[name] + np.log(args.scale)
    if all(f"rot_{i}" in names for i in range(4)):
        quat_wxyz = np.stack([vertex[f"rot_{i}"] for i in range(4)], axis=1).astype(np.float64)
        norms = np.linalg.norm(quat_wxyz, axis=1, keepdims=True)
        quat_wxyz = quat_wxyz / np.maximum(norms, 1e-12)
        rotations = Rotation.from_quat(quat_wxyz[:, [1, 2, 3, 0]])
        converted = Rotation.from_matrix(TRANSFORM) * rotations
        quat_xyzw = converted.as_quat()
        quat_wxyz = quat_xyzw[:, [3, 0, 1, 2]]
        for i in range(4):
            output[f"rot_{i}"] = quat_wxyz[:, i].astype(np.float32)
    args.target.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(output, "vertex")], text=False).write(str(args.target))
    metadata = {
        "source": str(args.source), "source_sha256": sha256(args.source),
        "target_sha256": sha256(args.target), "num_gaussians": len(vertex),
        "scale": args.scale,
        "transform": TRANSFORM.tolist(), "rotation_convention": "R_yup = T @ R_zup; PLY quaternion order wxyz",
    }
    args.target.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"target": str(args.target), "num_gaussians": len(vertex)}, indent=2))


if __name__ == "__main__":
    main()
