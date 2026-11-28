"""Generate a diagonal city→forest top-down semantic topology map (5×5 world).

The image covers the whole world footprint in the SAME orientation as the
rendered ``top`` preview (city anchor at grid [0,0] = image top-left; forest at
[4,4] = bottom-right), so encode it with topology ``flip_y: false`` (verified
against the debug contact sheet ``debug/topo_crops.png``).

The map is deliberately a *recognizable aerial* picture (city blocks, roads,
varied tree canopy) rather than flat color labels, so the CLIP vision tower
extracts meaningful semantic patch tokens.

Usage:
    python scripts/make_topo_map_diag.py --out assets/topology_maps/daycity_forest_5x5.png --size 1024
"""

from __future__ import annotations

import argparse
import os
import random

import numpy as np
from PIL import Image, ImageDraw


def _add_noise(arr: np.ndarray, amp: int, rng: random.Random) -> np.ndarray:
    noise = np.array([rng.randint(-amp, amp) for _ in range(arr.size)], dtype=np.int16).reshape(arr.shape)
    out = arr.astype(np.int16) + noise
    return np.clip(out, 0, 255).astype(np.uint8)


def make_map(size: int, seed: int = 42) -> Image.Image:
    rng = random.Random(seed)
    S = size
    img = Image.new("RGB", (S, S), (255, 255, 255))
    dr = ImageDraw.Draw(img)

    # City at top-left (u+v small, anchor [0,0]); forest at bottom-right
    # (u+v large, anchor [4,4]); blend in a band around u+v = 1.
    band = 0.18
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    u = xx / (S - 1)
    v = yy / (S - 1)
    d = (u + v - 1.0 + band) / (2 * band)  # 0 = pure city, 1 = pure forest
    d = np.clip(d, 0.0, 1.0)
    # smoothstep
    w = (d * d * (3 - 2 * d))[..., None]

    # Base city color (concrete grey) and forest color (deep green), blended.
    city_base = np.tile(np.array([150, 158, 168], dtype=np.float32), (S, S, 1))
    forest_base = np.tile(np.array([34, 96, 40], dtype=np.float32), (S, S, 1))
    base = city_base * (1 - w) + forest_base * w
    img = Image.fromarray(_add_noise(base.astype(np.uint8), 10, rng))
    dr = ImageDraw.Draw(img)

    # --- Road grid on an alpha layer so it fades out where forest dominates ---
    grid_n = 5 * 4  # quarter-tile resolution
    cell = S / grid_n
    road = 6
    road_layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    rd = ImageDraw.Draw(road_layer)
    road_color = np.array([64, 68, 76], dtype=np.float32)
    for gx in range(grid_n + 1):
        rd.rectangle([int(gx * cell) - road // 2, 0, int(gx * cell) + road // 2, S],
                     fill=(64, 68, 76, 255))
    for gy in range(grid_n + 1):
        rd.rectangle([0, int(gy * cell) - road // 2, S, int(gy * cell) + road // 2],
                     fill=(64, 68, 76, 255))
    # Alpha = city share (1-w), softened so roads vanish in the blend band.
    road_alpha = np.clip((1.0 - w[..., 0]) ** 1.5, 0, 1) * 255.0
    road_arr = np.array(road_layer)
    road_arr[..., 3] = road_alpha.astype(np.uint8)
    img = Image.alpha_composite(img.convert("RGBA"), Image.fromarray(road_arr)).convert("RGB")
    dr = ImageDraw.Draw(img)

    # Buildings: small blocks/rectangles with random heights implied by shading,
    # density decreasing along the diagonal.
    for gx in range(grid_n):
        for gy in range(grid_n):
            cx = (gx + 0.5) * cell
            cy = (gy + 0.5) * cell
            uu, vv = cx / S, cy / S
            dd = np.clip((uu + vv - 1.0 + band) / (2 * band), 0, 1)
            density = (1 - dd) ** 2
            if rng.random() > density:
                continue
            n_b = rng.randint(1, 3)
            for _ in range(n_b):
                bw = rng.randint(int(cell * 0.18), int(cell * 0.42))
                bh = rng.randint(int(cell * 0.18), int(cell * 0.42))
                bx = int(cx - cell * 0.4 + rng.randint(0, int(cell * 0.5)))
                by = int(cy - cell * 0.4 + rng.randint(0, int(cell * 0.5)))
                shade = rng.randint(120, 210)
                tint = rng.choice([(shade, shade, shade + 8), (shade - 6, shade + 2, shade + 14),
                                   (shade + 6, shade + 8, shade + 12)])
                dr.rectangle([bx, by, bx + bw, by + bh], fill=tint)

    # --- Forest layer: canopy blobs where w is high ---
    n_trees = 9000
    for _ in range(n_trees):
        cx = rng.randint(0, S - 1)
        cy = rng.randint(0, S - 1)
        density = float(w[cy, cx, 0])
        if rng.random() > density:
            continue
        r = rng.randint(3, 9)
        g = rng.randint(70, 140)
        leaf = (rng.randint(20, 46), g, rng.randint(28, 52))
        dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=leaf)

    # Subtle vignette border to mark the world square.
    dr.rectangle([0, 0, S - 1, S - 1], outline=(20, 24, 28), width=3)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/topology_maps/daycity_forest_5x5.png")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    img = make_map(args.size, args.seed)
    img.save(args.out)
    print(f"[topo] wrote {args.out} ({args.size}x{args.size}) city[top-left] → forest[bottom-right]")


if __name__ == "__main__":
    main()
