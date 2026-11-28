#!/usr/bin/env python3
"""Shift SLAT coords along planar axis 1, redecode with the SAME window grid.

§0.22 step 1b: if horizontal seams are local-j=0 decode artifacts, they stay put
when content shifts under fixed windows. If seams are baked into world SLAT, they
move with the content (~0.25 tile for shift=16 on stride=32).

Usage:
  python scripts/diag_shift_axis1_redecode.py \\
    --src outputs/anchorworld_5x5_diagonal_daycity_forest_ot_s80_clean_seed42 \\
    --out outputs/diag_ot_s80_shift_y16 \\
    --shift_y 16
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from core import _env  # noqa: F401


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="")
    ap.add_argument("--shift_y", type=int, default=16, help="subtract from voxel y (axis 1)")
    ap.add_argument("--logit_blend_sigma", type=float, default=16.0)
    ap.add_argument("--overlap_kernel_sigma", type=float, default=0.10)
    args = ap.parse_args()

    src = Path(args.src)
    if not src.is_absolute():
        src = _ROOT / src
    out = Path(args.out)
    if not out.is_absolute():
        out = _ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache").mkdir(exist_ok=True)
    (out / "debug").mkdir(exist_ok=True)

    cfg_path = Path(args.config) if args.config else src / "config.json"
    if not cfg_path.is_absolute():
        cfg_path = _ROOT / cfg_path
    cfg = json.loads(cfg_path.read_text())
    shutil.copy2(cfg_path, out / "config.json")

    coords = torch.load(src / "cache" / "world_coords.pt", map_location="cpu", weights_only=True)
    slat_obj = torch.load(src / "cache" / "world_slat.pt", map_location="cpu", weights_only=True)
    if isinstance(slat_obj, dict):
        feats = slat_obj["feats"]
    else:
        feats = slat_obj.feats.cpu() if hasattr(slat_obj, "feats") else slat_obj

    shift = int(args.shift_y)
    xyz = coords[:, 1:].clone()
    xyz[:, 1] = xyz[:, 1] - shift
    # keep in world [0, Sy)
    aw = cfg.get("anchorworld", {})
    grid = cfg.get("grid", {"w": 5, "h": 5})
    from core.anchorworld.window_morph import build_window_plan

    world, windows = build_window_plan(
        int(grid["w"]),
        int(grid["h"]),
        window_size=int(aw.get("window_size", 64)),
        overlap_ratio=float(aw.get("overlap_ratio", 0.5)),
    )
    sy = int(world[1])
    keep = (xyz[:, 1] >= 0) & (xyz[:, 1] < sy) & (xyz[:, 0] >= 0) & (xyz[:, 0] < world[0]) & (
        xyz[:, 2] >= 0
    ) & (xyz[:, 2] < world[2])
    n0 = int(coords.shape[0])
    coords2 = torch.zeros((int(keep.sum()), 4), dtype=coords.dtype)
    coords2[:, 0] = 0
    coords2[:, 1:] = xyz[keep]
    feats2 = feats[keep].contiguous()
    print(f"[shift] y-={shift}: kept {int(keep.sum())}/{n0} voxels  world={world}")

    torch.save(coords2, out / "cache" / "world_coords.pt")
    torch.save({"feats": feats2, "coords": coords2}, out / "cache" / "world_slat.pt")
    if (src / "cache" / "world_zs.pt").exists():
        shutil.copy2(src / "cache" / "world_zs.pt", out / "cache" / "world_zs.pt")

    # write a tiny plan for edge stats / observe
    (out / "debug" / "anchorworld_plan.json").write_text(
        json.dumps(
            {
                "world_voxel": list(world),
                "shift_y": shift,
                "note": "coords/feats y-shifted; windows unshifted — §0.22 1b",
            },
            indent=2,
        )
    )

    # decode via redecode path
    from core.anchorworld.world_multidiffusion import run_strict_anchorworld
    from trellis.pipelines import TrellisTextTo3DPipeline

    morph = dict(cfg.get("morphing", {}))
    morph["decode_mode"] = "logit_blend"
    morph["logit_blend_sigma"] = float(args.logit_blend_sigma)
    morph["logit_blend_emit"] = "overlap"
    morph["overlap_opacity_mode"] = "coverage"
    morph["overlap_kernel_sigma"] = float(args.overlap_kernel_sigma)
    morph["cond_fusion"] = morph.get("cond_fusion", "blend")
    # skip sampling
    morph["sparse_structure_steps"] = 0
    morph["slat_steps"] = 0

    print("[shift] loading TRELLIS text pipeline ...")
    pipe = TrellisTextTo3DPipeline.from_pretrained("JeffreyXiang/TRELLIS-text-xlarge")
    pipe.cuda()

    # Build minimal anchors from config for run_strict (may still need conds)
    # Prefer calling decode only.
    from core.anchorworld.decode_logit_blend import decode_slat_windows_logit_blend
    import trellis.modules.sparse as sp

    device = torch.device("cuda")
    coords_g = coords2.to(device)
    feats_g = feats2.to(device)
    slat = sp.SparseTensor(feats=feats_g, coords=coords_g)

    scene = decode_slat_windows_logit_blend(
        pipe,
        slat,
        coords_g,
        windows,
        str(out),
        tile_span=float(aw.get("tile_span", 1.0)),
        overlap_ratio=float(aw.get("overlap_ratio", 0.5)),
        flip_y=bool(aw.get("flip_y", True)),
        world_voxel=world,
        sigma_vox=float(args.logit_blend_sigma),
        emit_mode="overlap",
        kernel_sigma_local=float(args.overlap_kernel_sigma),
        opacity_mode="coverage",
    )
    print(f"[shift] scene: {scene}")
    meta = {
        "src": str(src),
        "shift_y": shift,
        "n_voxels": int(coords2.shape[0]),
        "hypothesis": "seams stay → decode-local; seams move → SLAT-baked",
    }
    (out / "gaussians_scene_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
