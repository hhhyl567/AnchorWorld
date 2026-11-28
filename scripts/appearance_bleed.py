#!/usr/bin/env python3
"""外观渗透量化：概念颜色（默认蓝=水）渗进城市街区的比例。

机制背景：SLAT 概念条件若按地图带场逐体素加权，带框带穿过每个窗口，
"blue water" 语义经窗口自注意力渗透同窗口建筑。provenance 策略（概念条件
只作用于复合中真正来自概念供体的体素）应使该指标回落。

指标（PLY 高斯 DC 颜色 c = sh·C0+0.5）：
- 城市街区盒（默认 PLY x∈[0.15,0.75], z∈[-0.75,-0.15], y>0.03）内：
  - blue_dominant：b > r+0.05 且 b > g+0.05 的高斯占比；
  - saturated_blue：(b − max(r,g)) > 0.15 的占比。
- 若 run 有 filaments 配置：带内（骨架距离 w>0.5）高斯的同两指标
  （河道本身应保持蓝）。

用法：
    python scripts/appearance_bleed.py --run outputs/<run> [--run ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

SH_C0 = 0.28209479177387814


def _load_rgb(ply_path: Path):
    v = PlyData.read(str(ply_path))["vertex"].data
    rgb = np.stack(
        [np.asarray(v[f"f_dc_{i}"], dtype=np.float64) * SH_C0 + 0.5 for i in range(3)],
        axis=-1,
    ).clip(0.0, 1.0)
    pos = np.stack(
        [np.asarray(v[k], dtype=np.float64) for k in ("x", "y", "z")], axis=-1
    )
    return pos, rgb


def _fracs(mask, rgb):
    if not int(mask.sum()):
        return {"n": 0, "blue_dominant": float("nan"), "saturated_blue": float("nan")}
    r, g, b = rgb[mask, 0], rgb[mask, 1], rgb[mask, 2]
    dom = (b > r + 0.05) & (b > g + 0.05)
    sat = (b - np.maximum(r, g)) > 0.15
    return {
        "n": int(mask.sum()),
        "blue_dominant": float(dom.mean()),
        "saturated_blue": float(sat.mean()),
    }


def bleed_metrics(run: Path) -> dict:
    run = Path(run)
    pos, rgb = _load_rgb(run / "gaussians_scene.ply")
    out = {"run": run.name}
    city = (
        (pos[:, 0] >= 0.15) & (pos[:, 0] <= 0.75)
        & (pos[:, 2] >= -0.75) & (pos[:, 2] <= -0.15)
        & (pos[:, 1] > 0.03)
    )
    out["city"] = _fracs(city, rgb)

    cfg_path = run / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        fil = cfg.get("filaments")
        if fil:
            from core.topo_field import skeleton_distance_weights

            # PLY → 世界体素：vx=(x+0.5)*64，vy=(-z+0.5)*64（flip_y 输出约定）
            vx = (pos[:, 0] + 0.5) * 64.0
            vy = (-pos[:, 2] + 0.5) * 64.0
            planar = np.stack([vx, vy], axis=1) / 64.0
            w = skeleton_distance_weights(
                fil["image"],
                fil["classes"][0].get("color", "black"),
                planar,
                extent=3.0,
                flip_y=bool(fil.get("flip_y", True)),
                half_width=float(fil.get("half_width", 3.5)),
                shoulder=float(fil.get("shoulder", 2.0)),
                color_tol=float(fil.get("color_tol", 0.25)),
            )
            out["band"] = _fracs(w > 0.5, rgb)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="append", required=True)
    args = ap.parse_args()
    for raw in args.run:
        run = Path(raw)
        if not run.is_absolute():
            run = _ROOT / run
        print(json.dumps(bleed_metrics(run), ensure_ascii=False))


if __name__ == "__main__":
    main()
