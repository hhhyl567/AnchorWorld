"""diag_global_decode_shifts.py — average K global decoder passes with shifted
swin window partitions, to test whether steep-slope combing is a swin-bucket
boundary artifact.

Loads cache/world_slat.pt saved by diag_global_decode.py, runs the GS decoder
K times with integer coord shifts, aligns the per-voxel raw output features
(offsets are defined relative to each voxel center; representation built with
the unshifted coords), averages, and exports one PLY (same gaussian count as a
single pass).

Usage:
    python scripts/diag_global_decode_shifts.py \
        --src outputs/diag_diagonal_global_decode \
        --shifts 0 4
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from core import _env  # noqa: F401


def decoder_raw(dec, slat):
    """Run decoder torso; return raw per-voxel output feats (before rep split)."""
    x = slat
    h = dec.input_layer(x)
    h = h + dec.pos_embedder(x.coords[:, 1:])
    h = h.type(dec.dtype)
    for block in dec.blocks:
        h = block(h)
    h = h.type(x.dtype)
    h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
    h = dec.out_layer(h)
    return h.feats.float()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--shifts", type=int, nargs="+", default=[0, 4])
    args = ap.parse_args()

    src = Path(args.src)
    if not src.is_absolute():
        src = _ROOT / src
    out = Path(args.out) if args.out else src.parent / (src.name + "_shiftavg")
    out.mkdir(parents=True, exist_ok=True)

    import trellis.modules.sparse as sp
    from core.trellis_text import load_trellis_text_pipeline
    from core.anchorworld.overlap_blend import _save_ply_vertices
    from plyfile import PlyData

    blob = torch.load(src / "cache" / "world_slat.pt", map_location="cuda", weights_only=True)
    coords = blob["coords"].cuda().int()
    feats = blob["feats"].cuda()
    print(f"[shiftavg] N={coords.shape[0]} shifts={args.shifts}")

    pipeline = load_trellis_text_pipeline()
    dec = pipeline.models["slat_decoder_gs"]
    for name, m in list(pipeline.models.items()):
        if m is not dec:
            m.cpu()
    gc.collect()
    torch.cuda.empty_cache()

    # Pass 0 establishes the coordinate order; every shifted pass must align to it.
    base = sp.SparseTensor(feats=feats, coords=coords)
    acc = None
    for sh in args.shifts:
        shift = torch.tensor([sh, sh, 0], device=coords.device, dtype=coords.dtype)
        c = torch.cat([coords[:, :1], coords[:, 1:] + shift[None]], dim=1)
        x = sp.SparseTensor(feats=feats, coords=c)
        with torch.no_grad():
            hf = decoder_raw(dec, x)
        # coords order is identical (same rows), so direct alignment is valid
        if acc is None:
            acc = hf.clone()
        else:
            acc += hf
        print(f"[shiftavg] pass shift={sh} done, alloc={torch.cuda.memory_allocated()/2**30:.1f} GiB")
        del x, hf
    acc /= len(args.shifts)

    # Build the representation with the UNSHIFTED coords.
    hav = sp.SparseTensor(feats=acc.to(feats.dtype), coords=coords)
    with torch.no_grad():
        gaussians = dec.to_representation(hav)
    g = gaussians[0]
    print(f"[shiftavg] gaussians={g.get_xyz.shape[0]}")

    ply_path = str(out / "gaussians_scene.ply")
    g.save_ply(ply_path)
    ply = PlyData.read(ply_path)
    v = np.array(ply["vertex"].data.copy())
    v["y"] = -v["y"]  # flip_y, as in tiled exporters
    _save_ply_vertices(ply_path, v)

    with open(out / "gaussians_scene_meta.json", "w") as f:
        json.dump(
            {
                "mode": "diag_global_shiftavg",
                "num_gaussians": int(v.shape[0]),
                "stride": 0.5,
                "tile_span": 1.0,
                "flip_y": True,
                "shifts": args.shifts,
            },
            f,
            indent=2,
        )
    import shutil

    shutil.copy2(src / "config.json", out / "config.json")
    from core.slat_utils import ply_to_splat

    ply_to_splat(ply_path, str(out / "gaussians_scene.splat"))
    from scripts.render_tile_previews import render_ply

    render_ply(
        ply_path,
        str(out / "previews"),
        res=800,
        views="top,high,oblique,oblique2,side",
        world_y_up=True,
    )
    print("[shiftavg] done →", out)


if __name__ == "__main__":
    main()
