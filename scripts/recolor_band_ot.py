"""recolor_band_ot：参考图 palette 的 OT 调色后处理（无类特化）。

动机（demo19 结论）：冻结文本 DiT 读不动视觉 token，图像 cond 无法把
参考图色调带进生成。改走确定性路线——生成后把带内高斯的 SH DC 颜色
在 Lab 空间用**高斯 OT（Bures–Wasserstein）仿射映射**对齐参考图palette：

    T(x) = μ_t + A (x − μ_s),  A = Σ_s^{-1/2} (Σ_s^{1/2} Σ_t Σ_s^{1/2})^{1/2} Σ_s^{-1/2}

仿射映射保留带内相对明暗/纹理结构，只把整体 palette 搬到参考图分布；
逐高斯混合权重取拓扑场 w（带芯 1、带缘渐出）→ 边缘无缝，无需新接缝处理。

用法: python scripts/recolor_band_ot.py <run_dir> [--ref assets/ref_jade_water.png]
      [--ply gaussians_scene_ringfix.ply] [--strength 1.0]
产物: <run>/gaussians_scene_recolor.ply
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData

SH_C0 = 0.28209479177387814


def rgb_to_lab(rgb):
    from skimage.color import rgb2lab

    return rgb2lab(np.clip(rgb, 0, 1).reshape(-1, 1, 3)).reshape(-1, 3)


def lab_to_rgb(lab):
    from skimage.color import lab2rgb

    return np.clip(lab2rgb(lab.reshape(-1, 1, 3)).reshape(-1, 3), 0, 1)


def gaussian_ot_map(src_lab, tgt_lab):
    """源/目标 Lab 云的高斯 OT 仿射映射参数 (mu_s, mu_t, A)。"""
    mu_s = src_lab.mean(axis=0)
    mu_t = tgt_lab.mean(axis=0)
    cov_s = np.cov((src_lab - mu_s).T) + 1e-6 * np.eye(3)
    cov_t = np.cov((tgt_lab - mu_t).T) + 1e-6 * np.eye(3)
    from scipy.linalg import sqrtm

    s_sqrt = sqrtm(cov_s)
    s_inv_sqrt = np.linalg.inv(s_sqrt)
    A = s_inv_sqrt @ sqrtm(s_sqrt @ cov_t @ s_sqrt) @ s_inv_sqrt
    return mu_s, mu_t, np.real(A)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ref", required=True, help="参考图路径")
    ap.add_argument("--ply", default="gaussians_scene_ringfix.ply")
    ap.add_argument("--strength", type=float, default=1.0,
                    help="调色强度上限（带芯）；带缘按拓扑场 w 渐出")
    ap.add_argument("--luma", choices=["full", "keep"], default="full",
                    help="full=Lab 三通道全搬；keep=只搬 ab 色度、L 保留源光照"
                    "（保留水面明暗 shading，避免'贴片感'）")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    fil = cfg["filaments"]

    from core.topo_field import skeleton_distance_weights
    import scripts.repair_band_ring as rbr
    import scripts.render_tile_previews as rtp

    ply_path = run / args.ply
    ply = PlyData.read(str(ply_path))
    gs = rtp.load_ply_gs(str(ply_path))
    xyz = gs["xyz"].cpu().numpy()
    gm = rbr.derive_grid(run, cfg, xyz)
    W, H, vpu = gm["W"], gm["H"], gm["vpu"]

    gx, gy = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
    planar = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=1).astype(np.float64) / vpu
    wmap = skeleton_distance_weights(
        fil["image"], fil["classes"][0].get("color", "black"), planar,
        extent=W / vpu,
        flip_y=gm["flip"], half_width=float(fil["half_width"]),
        shoulder=float(fil.get("shoulder", 2.0)),
        color_tol=float(fil.get("color_tol", 0.25)),
        width_from_ink=bool(fil.get("width_from_ink", False)),
        width_scale=float(fil.get("width_scale", 1.0)),
        min_half_width=float(fil.get("min_half_width", 0.0)),
    ).reshape(W, H) ** float(fil.get("w_power", 1.0))

    # 每个高斯取所在柱的场值 → 逐高斯混合权重
    vx = np.clip(np.rint((xyz[:, 0] - gm["x0"]) * vpu).astype(int), 0, W - 1)
    if gm["flip"]:
        vy = np.clip(np.rint((gm["z1"] - xyz[:, 2]) * vpu).astype(int), 0, H - 1)
    else:
        vy = np.clip(np.rint((xyz[:, 2] - gm["z0"]) * vpu).astype(int), 0, H - 1)
    alpha = wmap[vx, vy] * args.strength  # [N]
    sel = alpha > 1e-3
    print(f"带内高斯 {int(sel.sum())}/{len(xyz)} ({sel.mean() * 100:.1f}%)")

    # SH DC → RGB → Lab
    dc = np.stack([ply["vertex"].data[f"f_dc_{i}"] for i in range(3)], axis=1)
    rgb = 0.5 + SH_C0 * dc
    band_lab = rgb_to_lab(rgb[sel])

    ref = np.asarray(Image.open(args.ref).convert("RGB"), dtype=np.float32) / 255.0
    ref_lab = rgb_to_lab(ref.reshape(-1, 3))

    mu_s, mu_t, A = gaussian_ot_map(band_lab, ref_lab)
    print(f"源 Lab μ=({mu_s[0]:.1f},{mu_s[1]:.1f},{mu_s[2]:.1f}) → "
          f"目标 μ=({mu_t[0]:.1f},{mu_t[1]:.1f},{mu_t[2]:.1f})")

    mapped = (band_lab - mu_s) @ A.T + mu_t
    if args.luma == "keep":
        mapped[:, 0] = band_lab[:, 0]  # L 保留源光照，只搬色度
    out_lab = band_lab + alpha[sel, None] * (mapped - band_lab)
    out_rgb = lab_to_rgb(out_lab)

    new_vertex = ply["vertex"].data.copy()
    new_dc = (out_rgb - 0.5) / SH_C0
    idx = np.where(sel)[0]
    for i in range(3):
        col = new_vertex[f"f_dc_{i}"].copy()
        col[idx] = new_dc[:, i].astype(col.dtype)
        new_vertex[f"f_dc_{i}"] = col

    suffix = "" if args.luma == "full" else "_keep"
    out_path = run / f"gaussians_scene_recolor{suffix}.ply"
    from plyfile import PlyElement

    PlyData([PlyElement.describe(new_vertex, "vertex")], text=False).write(str(out_path))
    print(f"写出 {out_path}")


if __name__ == "__main__":
    main()
