#!/usr/bin/env python3
"""断点三症量化诊断：交叉口断口 / 装配段碎化 / 外观白斑。

对 unified run 输出：几何带内空洞位置、骨架节点（交叉口）邻域覆盖、
白斑与带/供体切换的位置关系，各出位置图 PNG。

用法：
    python scripts/diag_unified_breaks.py --run outputs/aw_unified_wall_seed42 [--run ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _w_map(cfg):
    from core.topo_field import skeleton_distance_weights

    fil = cfg["filaments"]
    gx, gy = np.meshgrid(np.arange(192), np.arange(192), indexing="ij")
    planar = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64) / 64.0
    return skeleton_distance_weights(
        fil["image"], fil["classes"][0].get("color", "black"), planar,
        extent=3.0, flip_y=bool(fil.get("flip_y", True)),
        half_width=float(fil.get("half_width", 3.5)),
        shoulder=float(fil.get("shoulder", 2.0)),
        color_tol=float(fil.get("color_tol", 0.25)),
    ).reshape(192, 192)


def diagnose(run: Path):
    import torch
    from scipy.ndimage import binary_dilation, convolve, label

    from core.topo_compose import grown_column_grid

    cfg = json.loads((run / "config.json").read_text())
    coords = torch.load(run / "cache" / "world_coords.pt", weights_only=True).cpu().numpy()
    w = _w_map(cfg)
    band = w > 0.5
    border = np.zeros_like(band)
    m = 12
    border[:m, :] = True; border[-m:, :] = True; border[:, :m] = True; border[:, -m:] = True
    band_int = band & ~border

    grown = grown_column_grid(coords, (192, 192), ground_pct=15.0, smooth_k=5, min_growth=4.0)
    occ = np.zeros((192, 192), dtype=bool)
    occ[coords[:, 1], coords[:, 2]] = True

    holes = band_int & ~grown
    hl, nh = label(holes, structure=np.ones((3, 3), int))
    hsizes = np.bincount(hl.ravel())[1:] if nh else np.array([], dtype=int)

    # 骨架节点（交叉口）
    from skimage.morphology import skeletonize
    skel = skeletonize(band)
    deg = convolve(skel.astype(np.int32), np.ones((3, 3), dtype=np.int32), mode="constant") - skel
    nodes = skel & (deg > 2)
    node_disk = binary_dilation(nodes, iterations=4)
    holes_at_junction = int((holes & node_disk).sum())
    holes_elsewhere = int((holes & ~node_disk).sum())

    # 供体切换处（donor_map 存在时）
    dm_path = run / "cache" / f"donor_map_{cfg['filaments']['classes'][0]['name']}.npy"
    switch_holes = None
    if dm_path.exists():
        dm = np.load(dm_path)
        sw = np.zeros_like(band)
        sw[:, :-1] |= dm[:, :-1] != dm[:, 1:]
        sw[:-1, :] |= dm[:-1, :] != dm[1:, :]
        sw &= (dm >= 0)  # 只算有供体处
        switch_holes = int((holes & binary_dilation(sw, iterations=1)).sum())

    # 白斑（顶视预览）vs 带
    top_png = run / "previews" / "gaussians_scene_top.png"
    white_at = {"band": 0, "off": 0, "junction": 0}
    if top_png.exists():
        im = np.asarray(Image.open(top_png).convert("RGB"), dtype=np.float64) / 255.0
        white = (im > 0.92).all(axis=-1)
        H, W = white.shape
        yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        # 预览顶视：行 = 翻转的 y，列 = x（192² 网格 → 图像）
        bx = np.clip((xx / (W - 1) * 191).astype(int), 0, 191)
        by = np.clip((yy / (H - 1) * 191).astype(int), 0, 191)
        white_at["band"] = int((white & band_int[by, bx]).sum())
        white_at["off"] = int((white & ~band_int[by, bx]).sum())
        white_at["junction"] = int((white & node_disk[by, bx]).sum())

    # 位置图
    vis = np.ones((192, 192, 3), dtype=np.uint8) * 255
    vis[band_int] = [210, 210, 255]
    vis[nodes] = [255, 200, 0]
    vis[holes] = [255, 0, 0]
    vis[grown & band_int] = [60, 200, 60]
    out_png = Path(f"outputs/diag_breaks_{run.name}.png")
    Image.fromarray(vis.transpose(1, 0, 2)[::-1].copy()).resize((768, 768), Image.NEAREST).save(out_png)

    return {
        "run": run.name,
        "hole_px": int(holes.sum()),
        "hole_components": int(nh),
        "hole_max": int(hsizes.max()) if nh else 0,
        "holes_at_junction": holes_at_junction,
        "holes_elsewhere": holes_elsewhere,
        "junction_nodes": int(nodes.sum()),
        "switch_holes": switch_holes,
        "white_at_band": white_at["band"],
        "white_at_off": white_at["off"],
        "white_at_junction": white_at["junction"],
        "map_png": str(out_png),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    args = ap.parse_args()
    for raw in args.run:
        run = Path(raw)
        if not run.is_absolute():
            run = _ROOT / run
        print(json.dumps(diagnose(run), ensure_ascii=False))


if __name__ == "__main__":
    main()
