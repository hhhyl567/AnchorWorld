#!/usr/bin/env python3
"""Drop a detached dark underside sheet from an existing scene PLY and realign.

Does not resample. Writes a new run directory with the culled PLY.

Usage:
  python scripts/cull_underside_ply.py \\
    --src outputs/aw_daycity_four_thin_seed2025 \\
    --out outputs/aw_daycity_four_thin_seed2025_nounder
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=float, default=0.5)
    ap.add_argument("--grid", type=int, default=5)
    ap.add_argument("--no_realign", action="store_true")
    args = ap.parse_args()

    from core.anchorworld.decode_logit_blend import (
        align_ground_heights,
        drop_detached_underside,
        gaussian_luma,
    )
    from core.anchorworld.overlap_blend import _load_ply_vertices, _save_ply_vertices

    src = Path(args.src)
    out = Path(args.out)
    if not src.is_absolute():
        src = _ROOT / src
    if not out.is_absolute():
        out = _ROOT / out
    ply_path = src / "gaussians_scene.ply"
    v = _load_ply_vertices(str(ply_path))
    keep, info = drop_detached_underside(
        v["y"], v["x"], v["z"], gaussian_luma(v),
        grid_w=args.grid, grid_h=args.grid, stride=args.stride,
    )
    culled = v[keep]
    if not args.no_realign:
        gy, _ground = align_ground_heights(
            culled["y"], culled["x"], culled["z"],
            grid_w=args.grid, grid_h=args.grid, stride=args.stride,
            percentile=15.0, smooth=1,
        )
        culled = culled.copy()
        culled["y"] = gy.astype(culled["y"].dtype)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "previews").mkdir()
    _save_ply_vertices(str(out / "gaussians_scene.ply"), culled)
    if (src / "config.json").exists():
        cfg = json.loads((src / "config.json").read_text())
        cfg.setdefault("morphing", {})["drop_underside"] = True
        (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    # Top/side metrics need coords; copy cache pointer-style if present.
    cache = src / "cache"
    if cache.is_dir():
        (out / "cache").mkdir()
        for name in ("world_coords.pt",):
            if (cache / name).exists():
                shutil.copy2(cache / name, out / "cache" / name)
    print(
        f"[cull_underside] {src.name} → {out.name} "
        f"boards={info['boards']} dropped={info['dropped']} kept={len(culled)}"
    )


if __name__ == "__main__":
    main()
