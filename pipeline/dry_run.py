"""
dry_run —— 无 GPU / 无 TRELLIS 权重的 build_world 骨架跑通。

用途
----
在没有 CUDA / 没下载 TRELLIS 权重 / 没装 spconv+flash-attn 的机器上，也能：

- 校验 config schema
- 计算 tile 权重、layout 顺序
- 为每 tile 写一个"合成 3DGS .ply"（点数 ~200，颜色由 tile 权重与 anchor label
  混合得出）—— 视觉上能看出 4 个角风格不同、中间是过渡
- 走完 `blend_wrapper.run` + `.splat` 转换 + viewer 挂载

因此 CI 里 `test_dry_run.py` 能端到端跑 `build_world.main(dry_run=True)`，
在 3 秒内完成，覆盖除采样以外的所有编排代码路径。

真实 GPU 跑法（`dry_run=False`）走原生 `pipeline/build_world.py::main`
路径，本模块不介入。
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


# label -> RGB (0..1)。仅供 dry-run 可视化；真跑不用。
_LABEL_COLORS: dict[str, tuple[float, float, float]] = {
    "electronic":     (0.15, 0.85, 1.00),  # cyan neon
    "anime":          (1.00, 0.55, 0.75),  # pink
    "remote-sensing": (0.30, 0.55, 0.25),  # olive
    "medieval":       (0.75, 0.55, 0.35),  # tan
}


def _label_color(label: str | None) -> tuple[float, float, float]:
    """把任意 label 稳定映射到 RGB。"""
    if label and label in _LABEL_COLORS:
        return _LABEL_COLORS[label]
    if not label:
        return (0.6, 0.6, 0.6)
    h = hashlib.md5(label.encode()).digest()
    return (h[0] / 255.0, h[1] / 255.0, h[2] / 255.0)


def _rgb_to_sh_dc(rgb: np.ndarray) -> np.ndarray:
    """RGB(0..1) → SH DC 系数（TRELLIS .ply 里存的 f_dc_i）。逆变换：
    color = SH0*SH_C0 + 0.5 → SH0 = (color-0.5)/SH_C0。"""
    SH_C0 = 0.28209479177387814
    return (rgb - 0.5) / SH_C0


def write_synthetic_tile_ply(
    ply_path: str,
    color_rgb: tuple[float, float, float],
    n_points: int = 250,
    tile_span: float = 1.0,
    seed: int = 0,
) -> None:
    """写一个 TRELLIS-shape 的 3DGS .ply，点云是 tile 中心的立方体噪声。

    字段与 TRELLIS Gaussian.save_ply 严格一致，14 个 f32：
    x y z, f_dc_{0,1,2}, opacity, scale_{0,1,2}, rot_{0,1,2,3}
    """
    from plyfile import PlyData, PlyElement

    fields = ["x", "y", "z",
              "f_dc_0", "f_dc_1", "f_dc_2",
              "opacity",
              "scale_0", "scale_1", "scale_2",
              "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.zeros(n_points, dtype=[(f, "f4") for f in fields])
    rng = np.random.default_rng(seed)
    half = tile_span / 2.0 * 0.9
    data["x"] = rng.uniform(-half, half, n_points)
    data["y"] = rng.uniform(-half, half, n_points)
    data["z"] = rng.uniform(-half, half, n_points)

    sh = _rgb_to_sh_dc(np.asarray(color_rgb, dtype=np.float32))
    data["f_dc_0"] = sh[0]
    data["f_dc_1"] = sh[1]
    data["f_dc_2"] = sh[2]

    # log-scale 空间：真实点大小 ~ exp(-3.5) ≈ 0.03
    data["scale_0"] = -3.5
    data["scale_1"] = -3.5
    data["scale_2"] = -3.5
    # opacity 经 sigmoid → 0.88
    data["opacity"] = 2.0
    # identity 四元数
    data["rot_0"] = 1.0

    el = PlyElement.describe(data, "vertex")
    PlyData([el], text=False).write(str(ply_path))


def synthesize_tiles(
    anchor_entries: list[dict],
    tiles: list[dict],
    out_dir: str,
    seed: int = 42,
    n_points_per_tile: int = 250,
) -> list[dict]:
    """按 tile weights 混色，为每 tile 写 `<x>,<y>/mesh.ply` + `tile_info.json`。

    Returns:
        per_tile_log 条目列表（build_world 里会 append 到 debug/per_tile_log.json）
    """
    labels = {a["id"]: a.get("label") for a in anchor_entries}
    per_tile_log: list[dict] = []
    for t in tiles:
        x, y = t["x"], t["y"]
        tile_dir = os.path.join(out_dir, f"{x},{y}")
        os.makedirs(tile_dir, exist_ok=True)

        # 加权混色
        weights = t["weights"]
        rgb = np.zeros(3, dtype=np.float32)
        wsum = 0.0
        for aid, w in weights.items():
            if w <= 0:
                continue
            c = np.asarray(_label_color(labels.get(aid)), dtype=np.float32)
            rgb += w * c
            wsum += w
        if wsum > 1e-6:
            rgb = rgb / wsum
        else:
            rgb = np.array([0.5, 0.5, 0.5], dtype=np.float32)

        write_synthetic_tile_ply(
            os.path.join(tile_dir, "mesh.ply"),
            tuple(rgb.tolist()),
            n_points=n_points_per_tile,
            seed=seed + x * 100 + y,
        )

        active = {aid: w for aid, w in weights.items() if w > 1e-3}
        info = {
            "position": [x, y],
            "is_anchor": t["is_anchor"],
            "anchor_id": t["anchor_id"],
            "label": labels.get(t["anchor_id"]),
            "weights": weights,
            "synthetic": True,
        }
        with open(os.path.join(tile_dir, "tile_info.json"), "w") as f:
            json.dump(info, f, indent=2)

        per_tile_log.append({
            "tile": f"({x},{y})",
            "elapsed_s": 0.0,
            "weights_active": active,
            "reused_solo": False,
            "synthetic": True,
        })
    return per_tile_log


def resolve_anchor_entries_dry(cfg: dict, config_dir: str) -> list[dict]:
    """dry-run 版 anchor 解析：跳过 FLUX / ControlNet；prompt 类 anchor 只留元数据。

    真跑（`_resolve_anchor_images`）会调 FLUX 出图。dry-run 里我们只关心
    id / label / position，image 字段留空但不报错。
    """
    resolved = []
    for a in cfg["anchors"]:
        entry = dict(a)
        if "image" in a:
            entry["image"] = os.path.join(config_dir, a["image"])
        # prompt 类保留原样，不生成图
        resolved.append(entry)
    return resolved
