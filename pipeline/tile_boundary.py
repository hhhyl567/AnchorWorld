"""
Pipeline layer: 对整个 tile 集合跑 SynCity 边界切片,写盘 ``cuts.json`` 供
``blend_wrapper`` 消费。 (Build28)

设计
----
每个 tile 目录 (``<out_dir>/<x>,<y>/mesh.ply``) 输出一个 ``cuts.json``:
```
{
    "rgb_cut":          {"min_x", "max_x", "min_y", "max_y"},
    "z_preserving_cut": {"min_x", "max_x", "min_y", "max_y"},
    "avg_z":            float
}
```
再在 ``<out_dir>/cuts_index.json`` 汇总 ``[(x,y) → path]``。

这层是**纯 numpy**,不依赖 CUDA / trellis / Blender —— dry-run 生成的合成 PLY
以及真跑出的 gaussian mesh.ply 都能吃。

与 SynCity 原版对齐点
--------------------
SynCity 走 Blender 生成 ``tile_info.json``,里面 ``rotation / scale_factor /
translation / plane_cos / plane_nos`` 由 blender 脚本抽出。我们只关心
**几何切片**部分(rgb_cut / z_preserving_cut / avg_z),这三个字段
``blend_gaussians.load_gaussian_from_tile`` 里被直接消费——移植过来后
血脉直连。

CLI
---
```
python -m pipeline.tile_boundary --out outputs/3x3_images
```
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from plyfile import PlyData

from core import _env  # noqa: F401
from core.tile_cutting import apply_cuts, find_cuts_from_vertex


def compute_cuts_for_tile(
    ply_path: str,
    num_bins: int = 128,
    rgb_threshold: float = 0.5,
    z_threshold: float = 0.05,
) -> dict[str, Any]:
    """读取单个 tile ``mesh.ply``, 返回 SynCity 兼容的 cuts dict。"""
    ply = PlyData.read(ply_path)
    v = ply["vertex"].data
    return find_cuts_from_vertex(
        v, num_bins=num_bins,
        rgb_threshold=rgb_threshold, z_threshold=z_threshold,
    )


def write_cuts(cuts: dict[str, Any], out_path: str) -> None:
    """把 ``cuts`` 写到 ``out_path`` (JSON, floats 保留 6 位小数)。"""
    def _rec(o):
        if isinstance(o, dict):
            return {k: _rec(v) for k, v in o.items()}
        if isinstance(o, (int, float, np.floating)):
            return round(float(o), 6)
        return o

    with open(out_path, "w") as f:
        json.dump(_rec(cuts), f, indent=2)


def run(
    out_dir: str,
    grid_shape: tuple[int, int],
    num_bins: int = 128,
    rgb_threshold: float = 0.5,
    z_threshold: float = 0.05,
    apply_inplace: bool = False,
) -> dict[str, Any]:
    """对 grid 上所有 tile 跑 find_cuts,写 ``<tile>/cuts.json``。

    Args:
        out_dir: 含 ``<x>,<y>/mesh.ply`` 的目录
        grid_shape: (W, H)
        num_bins: bin 划分粒度
        rgb_threshold: bin 平均色距离 / max_dist 阈值
        z_threshold: bin max_z 相对干净边界抬升阈值
        apply_inplace: 若 True, 在写 cuts.json 之外, 还把 ``mesh.ply`` 原地
            替换为 ``apply_cuts(v, cuts)`` 后的裁剪版, 并把原文件备份到
            ``mesh.uncut.ply``。默认 False (只写 cuts, 由 blend_wrapper 走
            延迟裁剪路径)。

    Returns:
        ``{"tiles": [{"x", "y", "cuts_path", "cuts", "elapsed_s"}, ...],
           "elapsed_s": float}``
    """
    W, H = grid_shape
    out_dir_p = Path(out_dir)
    tiles = []
    t0 = time.perf_counter()
    for y in range(H):
        for x in range(W):
            tile_dir = out_dir_p / f"{x},{y}"
            ply = tile_dir / "mesh.ply"
            if not ply.exists():
                raise FileNotFoundError(f"缺 tile ply: {ply}")
            ts = time.perf_counter()
            cuts = compute_cuts_for_tile(
                str(ply), num_bins=num_bins,
                rgb_threshold=rgb_threshold, z_threshold=z_threshold,
            )
            cuts_path = tile_dir / "cuts.json"
            write_cuts(cuts, str(cuts_path))
            if apply_inplace:
                backup = tile_dir / "mesh.uncut.ply"
                if not backup.exists():
                    os.rename(str(ply), str(backup))
                data = PlyData.read(str(backup))
                v = data["vertex"].data
                v_cut = apply_cuts(v, cuts)
                from plyfile import PlyElement

                PlyData([PlyElement.describe(v_cut, "vertex")], text=False).write(str(ply))
            tiles.append({
                "x": x, "y": y,
                "cuts_path": str(cuts_path),
                "cuts": cuts,
                "elapsed_s": time.perf_counter() - ts,
                "in_count": int(PlyData.read(str(ply))["vertex"].data.shape[0]),
            })

    idx_path = out_dir_p / "cuts_index.json"
    with open(idx_path, "w") as f:
        json.dump({
            "grid": [W, H],
            "num_bins": num_bins,
            "rgb_threshold": rgb_threshold,
            "z_threshold": z_threshold,
            "apply_inplace": apply_inplace,
            "tiles": [{
                "x": t["x"], "y": t["y"],
                "cuts_path": t["cuts_path"],
                "elapsed_s": round(t["elapsed_s"], 3),
                "in_count": t["in_count"],
            } for t in tiles],
        }, f, indent=2)

    return {
        "tiles": tiles,
        "elapsed_s": time.perf_counter() - t0,
    }


def _detect_grid_shape(out_dir: str) -> tuple[int, int]:
    """从目录里 ``<x>,<y>`` 命名推出 (W, H)。"""
    p = Path(out_dir)
    xs, ys = set(), set()
    for sub in p.iterdir():
        if sub.is_dir() and "," in sub.name:
            try:
                x, y = sub.name.split(",")
                xs.add(int(x))
                ys.add(int(y))
            except ValueError:
                continue
    if not xs or not ys:
        raise RuntimeError(f"找不到 <x>,<y> tile 目录: {out_dir}")
    return (max(xs) + 1, max(ys) + 1)


def main(
    out: str,
    grid: str | None = None,
    num_bins: int = 128,
    rgb_threshold: float = 0.5,
    z_threshold: float = 0.05,
    apply_inplace: bool = False,
) -> None:
    if grid is None:
        W, H = _detect_grid_shape(out)
    else:
        parts = grid.replace("x", ",").split(",")
        W, H = int(parts[0]), int(parts[1])
    result = run(out, (W, H), num_bins=num_bins,
                 rgb_threshold=rgb_threshold, z_threshold=z_threshold,
                 apply_inplace=apply_inplace)
    print(f"[tile_boundary] 处理 {len(result['tiles'])} tile, 用时 {result['elapsed_s']:.2f}s")
    for t in result["tiles"]:
        c = t["cuts"]
        print(f"  ({t['x']},{t['y']}) avg_z={c['avg_z']:.3f} "
              f"rgb_x=[{c['rgb_cut']['min_x']:.3f},{c['rgb_cut']['max_x']:.3f}] "
              f"z_x=[{c['z_preserving_cut']['min_x']:.3f},{c['z_preserving_cut']['max_x']:.3f}]")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
