#!/usr/bin/env python3
"""Filament narrow-band recolor（方法 C 窄带版，training-free）。

L1 已保证几何沿丝网络连续，但细线外观被 TRELLIS 先验 / 解码器尺度压成周围
biome。本脚本在解码后只改**落入目标带**的 Gaussian 颜色：

- PLY 平面坐标反推世界 tile 坐标（filament 场的索引空间，范围 0..extent）：
      world_x/64 = PLY_x + 0.5
      world_y/64 = 0.5 − PLY_z
- 由 FilamentField 取每类软权重 w；
- SH C0 → 颜色为  c = 0.5 + 0.28209479 · f_dc ；把 f_dc 朝目标类颜色做
  权重 w 的凸混合（带心全改、带边羽化），其余属性（位置 / 尺度 / opacity）
  不动。

输出新 PLY，再渲染顶视定量。

用法：
  python scripts/recolor_filament.py --run outputs/<run> [--strength 1.0]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_SH_C0 = 0.28209479177387814


def _color_to_sh(rgb: np.ndarray) -> np.ndarray:
    return (np.clip(rgb, 0.0, 1.0) - 0.5) / _SH_C0


def recolor_run(run: Path, *, strength: float = 1.0, suffix: str = "_recolor") -> Path:
    from plyfile import PlyData, PlyElement

    from core.topo_field import FilamentField, parse_filament_map

    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    fil = cfg["filaments"]

    parsed = parse_filament_map(fil["image"], fil["classes"],
                                feather_frac=float(fil.get("feather_frac", 0.012)),
                                color_tol=float(fil.get("color_tol", 0.25)))
    field = FilamentField(parsed, extent=3.0, flip_y=bool(fil.get("flip_y", True)))

    src_ply = run / "gaussians_scene.ply"
    ply = PlyData.read(str(src_ply))
    v = ply["vertex"]
    x = np.asarray(v["x"], dtype=np.float64)
    z = np.asarray(v["z"], dtype=np.float64)

    # PLY planar → world tile coords (filament field space).
    planar = np.stack([x + 0.5, 0.5 - z], axis=1)
    w = field.at_points(planar)  # [N,F]
    w = np.clip(w * float(strength), 0.0, 1.0)

    dc_names = ["f_dc_0", "f_dc_1", "f_dc_2"]
    dc = np.stack([np.asarray(v[n], dtype=np.float64) for n in dc_names], axis=1)  # [N,3]

    changed = 0
    for fi, cls in enumerate(parsed["classes"]):
        wf = w[:, fi]
        sel = wf > 1e-4
        if not bool(sel.any()):
            continue
        # Map ink color (``color``) matches the map; the painted appearance is
        # ``appearance`` (defaults to color) — e.g. black ink but gray asphalt.
        target = cls.get("appearance", cls.get("color"))
        if target is None:
            raise ValueError(f"class {cls['name']} needs a color/appearance")
        sh_t = _color_to_sh(np.asarray(target, dtype=np.float64))
        dc[sel] = dc[sel] * (1.0 - wf[sel, None]) + sh_t[None, :] * wf[sel, None]
        changed += int(sel.sum())

    # Write into a copied vertex array.
    data = v.data.copy()
    for j, n in enumerate(dc_names):
        data[n] = dc[:, j].astype(data[n].dtype)
    el = PlyElement.describe(data, v.name)
    props = [p.name for p in ply["vertex"].properties]
    # Preserve the original property order/elements: rebuild vertex only.
    new_ply = PlyData([el] + list(ply.elements[1:]), text=False, byte_order=ply.byte_order)

    out_ply = run / f"gaussians_scene{suffix}.ply"
    new_ply.write(str(out_ply))
    print(f"[recolor] recolored {changed} gaussians → {out_ply}")
    return out_ply


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--suffix", default="_recolor")
    args = ap.parse_args()
    run = Path(args.run)
    if not run.is_absolute():
        run = _ROOT / run
    recolor_run(run, strength=args.strength, suffix=args.suffix)


if __name__ == "__main__":
    main()
