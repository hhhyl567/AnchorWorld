#!/usr/bin/env python3
"""Universal per-tile color harmonization for cross-tile filament objects.

For each tile, match the color statistics (mean & covariance-free variance in
Lab) of the filament Gaussians to the LOCAL environment Gaussians in that same
tile, then blend by a fixed strength. Texture (per-Gaussian variation) is
preserved; only luminance/contrast/hue are pulled toward the surroundings.

The algorithm is concept-agnostic — same fixed parameters for river, road,
wall, shelterbelt, desert — and operates on the final PLY (no core re-decode).

PLY layout: gaussian world planar coords are (x+0.5, -z+0.5); tile edge = 1.0.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _load_run_colors(ply_path: str):
    from plyfile import PlyData
    p = PlyData.read(ply_path)["vertex"]
    x = np.asarray(p["x"], np.float64); z = np.asarray(p["z"], np.float64)
    fdc = np.stack([np.asarray(p["f_dc_0"]), np.asarray(p["f_dc_1"]),
                    np.asarray(p["f_dc_2"])], axis=1).astype(np.float64)
    opacity = np.asarray(p["opacity"], np.float64)
    return p, np.stack([x + 0.5, -z + 0.5], axis=1), fdc, opacity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--map_image", default="assets/topology_maps/random_road_map_rot180.png")
    ap.add_argument("--out", required=True)
    ap.add_argument("--band_thresh", type=float, default=0.18,
                    help="gaussian is filament when weight exceeds this")
    ap.add_argument("--strength", type=float, default=0.45,
                    help="fixed share of env-matched color (concept-agnostic)")
    ap.add_argument("--tile_edge", type=float, default=1.0)
    ap.add_argument("--grid", type=int, default=5)
    args = ap.parse_args()

    from skimage.color import rgb2lab, lab2rgb
    from core.topo_field import skeleton_distance_weights

    SH_C0 = 0.28209479177387814
    vertex, planar, fdc, opacity_logit = _load_run_colors(args.ply)
    n = planar.shape[0]
    rgb = np.clip(fdc * SH_C0 + 0.5, 0.0, 1.0)

    # Filament weight per gaussian (world planar over extent 3).
    w = skeleton_distance_weights(
        args.map_image, "black", planar, extent=3.0, flip_y=True,
        half_width=3.5, shoulder=2.0,
    )
    is_band = w > args.band_thresh
    tile_ix = np.clip(np.floor(planar / args.tile_edge).astype(int), 0, args.grid - 1)

    # Per-tile environment Lab statistics, then smooth across neighboring
    # tiles so a continuous filament does not step in color at tile edges.
    G = args.grid
    tmean = np.zeros((G, G, 3)); tstd = np.zeros((G, G, 3)); have = np.zeros((G, G), bool)
    in_tile_map = {}
    for ty in range(G):
        for tx in range(G):
            in_tile = (tile_ix[:, 0] == tx) & (tile_ix[:, 1] == ty)
            in_tile_map[(tx, ty)] = in_tile
            env = in_tile & ~is_band
            if int(env.sum()) < 200:
                env = ~is_band
            if int(env.sum()) >= 200:
                lab_e = rgb2lab(rgb[env].reshape(-1, 1, 3)).reshape(-1, 3)
                tmean[ty, tx] = lab_e.mean(0); tstd[ty, tx] = lab_e.std(0)
                have[ty, tx] = True
    glob_lab = rgb2lab(rgb[~is_band].reshape(-1, 1, 3)).reshape(-1, 3)
    gm, gs_ = glob_lab.mean(0), glob_lab.std(0)
    # fill missing tiles with global stats before smoothing
    tmean[~have] = gm; tstd[~have] = gs_

    from scipy.ndimage import gaussian_filter
    sm_mean = np.stack([gaussian_filter(tmean[..., c], 0.8) for c in range(3)], axis=-1)
    sm_std = np.stack([gaussian_filter(tstd[..., c], 0.8) for c in range(3)], axis=-1)

    new_rgb = rgb.copy()
    n_rec = 0
    for ty in range(G):
        for tx in range(G):
            band = in_tile_map[(tx, ty)] & is_band
            if int(band.sum()) < 200:
                continue
            lab_b = rgb2lab(rgb[band].reshape(-1, 1, 3)).reshape(-1, 3)
            mb, sb = lab_b.mean(0), lab_b.std(0) + 1e-6
            me, se = sm_mean[ty, tx], sm_std[ty, tx] + 1e-6
            matched = (lab_b - mb) / sb * se + me
            a = args.strength
            lab_out = lab_b * (1 - a) + matched * a
            out = lab2rgb(lab_out.reshape(-1, 1, 3)).reshape(-1, 3)
            new_rgb[band] = np.clip(out, 0.0, 1.0)
            n_rec += int(band.sum())

    # Re-encode to SH0 f_dc and save a PLY with only colors changed.
    new_fdc = (new_rgb - 0.5) / SH_C0
    vertex["f_dc_0"] = new_fdc[:, 0].astype(np.float32)
    vertex["f_dc_1"] = new_fdc[:, 1].astype(np.float32)
    vertex["f_dc_2"] = new_fdc[:, 2].astype(np.float32)
    from plyfile import PlyData, PlyElement
    el = PlyElement.describe(vertex.data, "vertex")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([el]).write(str(out_path))

    # Numeric report per bin.
    for tag, sel in [("core", w > .8), ("edge", (w > .2) & (w <= .5)),
                     ("env", w <= .1)]:
        c = new_rgb[sel].mean(0)
        print(f"  {tag:5s} R={c[0]:.3f} G={c[1]:.3f} B={c[2]:.3f}")
    print(f"[recolor] recolored {n_rec} gaussians → {out_path}")


if __name__ == "__main__":
    main()
