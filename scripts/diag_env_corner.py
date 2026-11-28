#!/usr/bin/env python3
"""环境世界质量快评：角占用率 + 白柱分布（对照 env 质量/城市角稀疏用）。

用法：
    python scripts/diag_env_corner.py outputs/<run> [outputs/<run2> ...]

对每个 run 的 gaussians_scene.ply：
  - 8x8 块柱占用率（PLY 高斯 → 体素柱，世界坐标 (x+0.5)*64 / (z+2.5)*64）
  - 白柱（RGB=f_dc*SH_C0+0.5，min>0.92）按 1/4 象限与 12x12 块分布
  - 白柱总数与占比
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData

C0 = 0.28209479177387814


def analyze(run: str) -> None:
    ply = Path(run) / "gaussians_scene.ply"
    v = PlyData.read(str(ply))["vertex"].data
    vx = np.clip(np.rint((v["x"] + 0.5) * 64).astype(int), 0, 191)
    vy = np.clip(np.rint((v["z"] + 2.5) * 64).astype(int), 0, 191)
    occ = np.zeros((192, 192), dtype=bool)
    occ[vx, vy] = True
    rgb = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1) * C0 + 0.5
    white = rgb.min(1) > 0.92
    wcol = np.zeros((192, 192), dtype=bool)
    wcol[vx[white], vy[white]] = True
    print(f"\n=== {run} ===")
    print(f"高斯 {len(v):,} | 占用柱 {int(occ.sum()):,}/36,864 "
          f"({100*occ.mean():.1f}%) | 白柱 {int(wcol.sum()):,}")
    # 渲染顶视：图左=体素 x 小、图下=体素 y 小（city 锚 @grid[0,0] → 图左下）
    for name, sl in [("左下(城市角)", (slice(0, 96), slice(0, 96))),
                     ("左上", (slice(0, 96), slice(96, 192))),
                     ("右下", (slice(96, 192), slice(0, 96))),
                     ("右上(森林)", (slice(96, 192), slice(96, 192)))]:
        print(f"  {name}: 占用 {100*occ[sl].mean():.1f}%  白柱 {int(wcol[sl].sum()):,}")
    print("白柱密度（12x12 块，x→ y↓，数字=min(白柱,9)）：")
    for y0 in range(0, 192, 12):
        row = ""
        for x0 in range(0, 192, 12):
            n = int(wcol[y0:y0 + 12, x0:x0 + 12].sum())
            row += str(min(n, 9)) if n else "."
        print(f"y{y0:3d} {row}")


if __name__ == "__main__":
    for r in sys.argv[1:]:
        analyze(r)
