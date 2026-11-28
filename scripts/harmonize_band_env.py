"""harmonize_band_env：环境抽样参考 + 带缘缓冲融合的调色后处理（无类特化）。

动机（2026-10-18 路线收束）：生成期的环境融入（conj/joint 条件）会让环境 token
参与概念生成，出现「楼房表面长进河里」这类几何污染；而纯文本基线（demo22b）的
物体又与周围完全割裂。本脚本把「参考图路线」的参考来源从手工图片换成**环境自身**：

  1. 环境抽样参考：以带外环境柱的表面色（opacity 加权柱均值）为样本，经最近邻
     填补 + 高斯平滑得到空间变化的本地参考色场 E(c)——等价于「从物体周围抽样
     形成参考图」，且逐位置变化（城市段参考灰、森林段参考绿）。
     --dump-ref 可把抽样云导出为 PNG，直接充当 recolor_band_ot.py --ref 的
     参考图（全局 palette 变体）。
  2. 缓冲带融合：带芯按 s_core、带缘（w 渐出区）按 s_edge 向 E(c) 拉拢
     （Lab 空间，L 通道按 luma_factor 打折以保留物体自身明暗），边缘自然
     过渡到环境；带外 ring 体素内的环境柱反向向带缘色轻拉 s_env，
     双向收缝。全部强度为 CLI 旋钮，无任何类别/颜色常数。

只改 f_dc，不增删高斯、不动几何。

用法：
    python scripts/harmonize_band_env.py outputs/<run>
        [--ply gaussians_scene_ringfix.ply] [--core 0.2] [--edge 0.55]
        [--env-ring 3] [--env-strength 0.3] [--luma-factor 0.5]
        [--radius 8] [--dump-ref env_ref.png]
产物: <run>/gaussians_scene_harm.ply
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.ndimage import distance_transform_edt, gaussian_filter

SH_C0 = 0.28209479177387814

import sys

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

import render_tile_previews as rtp  # noqa: E402
import repair_band_ring as rbr  # noqa: E402
from core.topo_field import skeleton_distance_weights  # noqa: E402
from recolor_band_ot import lab_to_rgb, rgb_to_lab  # noqa: E402


def _column_mean_rgb(rgb, weights, col_idx, ncols):
    """opacity 加权的逐柱均值色 → (mean[ncols,3], count[ncols])。"""
    cnt = np.bincount(col_idx, weights=weights, minlength=ncols)
    mean = np.zeros((ncols, 3), dtype=np.float64)
    for ch in range(3):
        mean[:, ch] = np.bincount(col_idx, weights=weights * rgb[:, ch], minlength=ncols)
    valid = cnt > 1e-6
    mean[valid] /= cnt[valid, None]
    return mean, valid


def _fill_smooth(field3, valid_mask, sigma):
    """无效柱最近邻填补后高斯平滑，返回全场 [W,H,3]。"""
    W, H = valid_mask.shape
    fill_idx = distance_transform_edt(~valid_mask, return_distances=False, return_indices=True)
    out = field3.reshape(W, H, 3)[fill_idx[0], fill_idx[1]]
    if sigma > 0:
        out = np.stack([gaussian_filter(out[..., ch], sigma) for ch in range(3)], axis=-1)
    return out


def _poisson_delta(t_lab, band_col, lam, ring_iter, anchor_w=1.0):
    """梯度域（screened Poisson）校正场 δ [W,H,3]。

    min_δ  anchor·Σ_带内 |δ−t|² + lam·Σ_{c~c'} |δ_c−δ_{c'}|²，
    求解域 = 带外扩 ring_iter+2 柱，外环 Dirichlet δ=0（远场不动）。
    δ 光滑 ⇒ 逐高斯加 δ 严格保留物体自身梯度（纹理），只弯低频色调；
    anchor/lam 决定带内贴合度 vs 光滑性（平滑尺度 ≈ sqrt(lam/anchor)）。
    三个 Lab 通道共享同一稀疏矩阵，分解一次解三次。
    """
    from scipy.ndimage import binary_dilation, binary_erosion
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import factorized

    W, H = band_col.shape
    region = binary_dilation(band_col, iterations=int(ring_iter) + 2)
    boundary = region & ~binary_erosion(region)
    interior = region & ~boundary
    pid = -np.ones((W, H), dtype=np.int64)
    pts = np.argwhere(region)
    pid[region] = np.arange(len(pts))

    rows, cols, vals = [], [], []
    b_mask = np.zeros(len(pts), dtype=bool)  # 是否内点（否则 Dirichlet 0）
    b0 = np.zeros(len(pts))
    for k, (x, y) in enumerate(pts):
        if not interior[x, y]:
            rows.append(k); cols.append(k); vals.append(1.0)
            continue
        anchor = float(anchor_w) if band_col[x, y] else 0.0
        diag = anchor
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            diag += lam
            if 0 <= nx < W and 0 <= ny < H and region[nx, ny]:
                rows.append(k); cols.append(pid[nx, ny]); vals.append(-lam)
        rows.append(k); cols.append(k); vals.append(diag)
        b_mask[k] = band_col[x, y]
    A = coo_matrix((vals, (rows, cols)), shape=(len(pts), len(pts))).tocsr()
    solve = factorized(A.tocsc())

    t_pts = t_lab[pts[:, 0], pts[:, 1]]            # [P,3]（带外点为 0）
    rhs = np.where(b_mask[:, None], t_pts * float(anchor_w), 0.0)
    delta_pts = np.stack([solve(rhs[:, ch]) for ch in range(3)], axis=1)
    delta = np.zeros((W, H, 3))
    delta[pts[:, 0], pts[:, 1]] = delta_pts
    return delta


def _seam_contrast(B_lab, E_lab, band_col, chroma_w=1.0):
    """带缘接缝对比度：带侧边界柱处 |B(c)−E(c)|（Lab ΔE76）均值。

    只取带侧最外圈柱（邻接非带柱的带柱），带芯深处不参与——接缝问题
    本来就是边界两侧的色阶跳变。B/E 均为填补+平滑后的全场，无需 valid 掩码。
    ``chroma_w < 1`` 时按 a*b* 折扣计量——与色度保护后的实际校正空间一致
    （闭环测量的应是「我们打算修正的差距」，物体固有色差不计入）。
    """
    from scipy.ndimage import binary_erosion

    edge = band_col & ~binary_erosion(band_col)
    if not edge.any():
        return 0.0
    d = B_lab[edge] - E_lab[edge]
    d = d * np.array([1.0, float(chroma_w), float(chroma_w)])
    return float(np.linalg.norm(d, axis=-1).mean())


def _adapt_factor(delta_e, tau, lo, hi):
    """自适应强度因子：接缝对比度相对目标 τ 的比例，夹在 [lo, hi]。

    接缝本来就小 ⇒ 少拉（保物体自身色调）；接缝大 ⇒ 多拉（封顶防过冲）。
    与物体类别/提示词无关，只看实测几何-外观统计。
    """
    if tau <= 0:
        return 1.0
    return float(np.clip(delta_e / tau, lo, hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ply", default="gaussians_scene_ringfix.ply")
    ap.add_argument("--method", choices=["poisson", "ramp"], default="poisson",
                    help="poisson=梯度域校正场（保纹理）；ramp=旧版点态线性混合")
    ap.add_argument("--lam", type=float, default=4.0,
                    help="poisson 光滑权重 λ；融合过渡尺度 ≈ sqrt(λ/anchor) 体素")
    ap.add_argument("--anchor", type=float, default=4.0,
                    help="poisson 带内锚定权重 α；越大校正越贴合 E(c)")
    ap.add_argument("--tau", type=float, default=12.0,
                    help="自适应目标接缝对比度（Lab ΔE76）；实测接缝=τ 时强度因子=1")
    ap.add_argument("--adapt-min", type=float, default=0.25, help="自适应因子下限")
    ap.add_argument("--adapt-max", type=float, default=1.0,
                    help="自适应因子上限。>1 的放大在 2026-10-19 弃用：高接缝对比度"
                    "既可能是缺陷也可能是物体固有色差（蓝河 vs 绿岸），放大色度"
                    "拉拢会把水拉绿；自适应只降不增")
    ap.add_argument("--no-adaptive", action="store_true",
                    help="关闭接缝对比度自适应（anchor/env-strength 按字面值）")
    ap.add_argument("--chroma-factor", type=float, default=0.35,
                    help="a*b* 色度通道的校正折扣（保物体固有色相，只融明度/色调低频）")
    ap.add_argument("--strength", type=float, default=1.0,
                    help="poisson 校正场整体强度（1=完全按 E(c) 校正低频色调）")
    ap.add_argument("--core", type=float, default=0.2, help="[ramp] 带芯（w→1）拉拢强度")
    ap.add_argument("--edge", type=float, default=0.55, help="[ramp] 带缘（w≈0.15）拉拢强度")
    ap.add_argument("--w-lo", type=float, default=0.15)
    ap.add_argument("--w-hi", type=float, default=0.6)
    ap.add_argument("--luma-factor", type=float, default=0.5,
                    help="L 通道拉拢强度的折扣（保物体自身明暗）")
    ap.add_argument("--env-ring", type=float, default=3.0,
                    help="带外缓冲环宽（体素）；0 = 不动环境侧")
    ap.add_argument("--env-strength", type=float, default=0.3,
                    help="缓冲环内环境柱向带缘色拉拢强度（环缘渐出到 0）")
    ap.add_argument("--radius", type=float, default=8.0,
                    help="环境参考的空间平滑半径（体素）；越大越全局")
    ap.add_argument("--dump-ref", default="", help="把环境抽样云导出为 PNG 参考图")
    ap.add_argument("--out", default="", help="输出 ply 名（默认 gaussians_scene_harm.ply）")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    fil = cfg["filaments"]

    ply_path = run / args.ply
    ply = PlyData.read(str(ply_path))
    gs = rtp.load_ply_gs(str(ply_path))
    xyz = gs["xyz"].cpu().numpy()
    n = len(xyz)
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

    vx = np.clip(np.rint((xyz[:, 0] - gm["x0"]) * vpu).astype(int), 0, W - 1)
    if gm["flip"]:
        vy = np.clip(np.rint((gm["z1"] - xyz[:, 2]) * vpu).astype(int), 0, H - 1)
    else:
        vy = np.clip(np.rint((xyz[:, 2] - gm["z0"]) * vpu).astype(int), 0, H - 1)
    col_idx = vx * H + vy  # 与 wmap[vx,vy] / reshape(W,H) 的轴序一致

    dc = np.stack([ply["vertex"].data[f"f_dc_{i}"] for i in range(3)], axis=1)
    rgb = 0.5 + SH_C0 * dc
    opa = 1.0 / (1.0 + np.exp(-ply["vertex"].data["opacity"].astype(np.float64)))

    # ---- 逐柱表面色（opacity 加权） ----
    mean_rgb, has_mass = _column_mean_rgb(rgb, opa, col_idx, W * H)
    opaque_cnt = np.bincount(col_idx, weights=(opa > 0.5).astype(np.float64), minlength=W * H)
    valid = (has_mass & (opaque_cnt >= 8)).reshape(W, H)
    mean2d = mean_rgb.reshape(W, H, 3)

    band_col = wmap >= 0.05
    env_valid = valid & ~band_col
    band_valid = valid & band_col
    print(f"柱 {W}x{H}：有效 {int(valid.sum())}，环境 {int(env_valid.sum())}，带 {int(band_valid.sum())}")

    if not env_valid.any() or not band_valid.any():
        raise SystemExit("环境或带柱无一有效，无法抽样")

    # ---- 本地环境参考色场 E(c) 与带色场 B(c) ----
    E = _fill_smooth(mean2d, env_valid, sigma=args.radius / 2.0)
    B = _fill_smooth(mean2d, band_valid, sigma=1.0)
    E_map_lab = rgb_to_lab(E.reshape(-1, 3)).reshape(W, H, 3)
    B_map_lab = rgb_to_lab(B.reshape(-1, 3)).reshape(W, H, 3)

    # ---- 接缝对比度测量 + 自适应强度（普世：只看实测统计，与类别无关） ----
    # 闭环测量与校正同空间：a*b* 按 chroma_factor 折扣——物体固有色差
    # （蓝河 vs 绿岸）不是接缝缺陷，不计入、也不放大纠正强度。
    cf = float(args.chroma_factor)
    seam0 = _seam_contrast(B_map_lab, E_map_lab, band_col, chroma_w=cf)
    adapt = 1.0 if args.no_adaptive else _adapt_factor(
        seam0, args.tau, args.adapt_min, args.adapt_max)
    anchor_eff = args.anchor * adapt
    env_strength_eff = args.env_strength * adapt
    print(f"接缝对比度 ΔE0={seam0:.1f}（τ={args.tau}）→ 因子 {adapt:.2f}："
          f"anchor {args.anchor}→{anchor_eff:.2f}，env_strength {args.env_strength}→{env_strength_eff:.2f}")

    if args.dump_ref:
        # 环境抽样云 → 参考图（可直接喂 recolor_band_ot.py --ref）
        from PIL import Image

        samples = mean2d[env_valid]
        take = samples[np.random.default_rng(0).choice(len(samples), 256 * 256, replace=True)]
        Image.fromarray((np.clip(take.reshape(256, 256, 3), 0, 1) * 255).astype(np.uint8)).save(args.dump_ref)
        print(f"环境抽样参考图 → {args.dump_ref}")

    # ---- 逐高斯强度 ----
    w_col = wmap.reshape(-1)[col_idx]
    d_out = distance_transform_edt(~band_col)                 # 环境柱到带的距离（体素）
    s_env = np.zeros(n)
    if args.env_ring > 0 and env_strength_eff > 0:
        d_flat = d_out.reshape(-1)[col_idx]
        ring = (w_col < 0.05) & (d_flat <= args.env_ring) & (d_flat > 0)
        s_env = np.where(ring, env_strength_eff * (1.0 - d_flat / args.env_ring), 0.0)

    seam1 = None
    if args.method == "poisson":
        # 目标校正 t = E − u0（带内，Lab）；解光滑校正场 δ，外环 Dirichlet 0。
        # 色度保护：δ 的 a*b* 分量按 chroma_factor 折扣——保物体固有色相，
        # 只把明度/低频色调向环境融合（全幅度色度拉拢会把蓝河漂绿）。
        t_lab = np.where(band_col[..., None], E_map_lab - B_map_lab, 0.0)
        delta = _poisson_delta(t_lab, band_col, args.lam, int(args.env_ring), anchor_eff)
        delta[..., 1:] *= cf
        B2 = B_map_lab + delta * args.strength
        B2[..., 0] = B_map_lab[..., 0] + (delta[..., 0] * args.strength) * args.luma_factor
        seam1 = _seam_contrast(B2, E_map_lab, band_col, chroma_w=cf)
        sel = (w_col >= 0.05) | (s_env > 1e-3)
        idx = np.where(sel)[0]
        print(f"[poisson] λ={args.lam} α={anchor_eff:.2f} strength={args.strength}；"
              f"校正后接缝 ΔE1={seam1:.1f}；调色高斯 {len(idx)}/{n}"
              f"（带侧 {int((w_col >= 0.05).sum())}，环境环侧 {int((s_env > 1e-3).sum())}）")
        src_lab = rgb_to_lab(rgb[idx])
        d_g = delta.reshape(-1, 3)[col_idx[idx]] * args.strength
        d_g[:, 0] *= args.luma_factor                       # L 分量打折保明暗
        B_lab = rgb_to_lab(B.reshape(-1, 3)[col_idx[idx]])
        s_e = s_env[idx][:, None]
        d_env = s_e * (B_lab - src_lab)
        d_env[:, 1:] *= cf                                  # env 环色度同样保护
        tgt_lab = src_lab + d_g + d_env
        # env 环的 L 分量同样打折：撤回全额 L 拉拢、换成折后值
        tgt_lab[:, 0] -= s_e[:, 0] * (1.0 - args.luma_factor) * (B_lab[:, 0] - src_lab[:, 0])
        out_rgb = lab_to_rgb(tgt_lab)
    else:
        t = np.clip((w_col - args.w_lo) / max(args.w_hi - args.w_lo, 1e-6), 0, 1)
        s_obj = args.edge + (args.core - args.edge) * t          # 带缘大、带芯小
        s_obj = np.where(w_col >= 0.05, s_obj, 0.0)

        sel = (s_obj > 1e-3) | (s_env > 1e-3)
        idx = np.where(sel)[0]
        print(f"[ramp] 调色高斯 {len(idx)}/{n}（带侧 {int((s_obj > 1e-3).sum())}，"
              f"环境环侧 {int((s_env > 1e-3).sum())}）")

        src_lab = rgb_to_lab(rgb[idx])
        E_lab = rgb_to_lab(E.reshape(-1, 3)[col_idx[idx]])
        B_lab = rgb_to_lab(B.reshape(-1, 3)[col_idx[idx]])

        s_o = s_obj[idx][:, None]
        s_e = s_env[idx][:, None]
        d_pull = s_o * (E_lab - src_lab) + s_e * (B_lab - src_lab)
        d_pull[:, 1:] *= cf                                 # 色度保护
        tgt_lab = src_lab + d_pull
        # L 通道打折：总偏移 = s_o+s_e 上的 L 分量缩放
        l_scale = (s_o * args.luma_factor + s_e * args.luma_factor)[:, 0]
        tgt_lab[:, 0] = src_lab[:, 0] + l_scale * (
            (s_o[:, 0] * E_lab[:, 0] + s_e[:, 0] * B_lab[:, 0])
            / np.maximum(s_o[:, 0] + s_e[:, 0], 1e-6) - src_lab[:, 0]
        )
        out_rgb = lab_to_rgb(tgt_lab)

    new_vertex = ply["vertex"].data.copy()
    new_dc = (out_rgb - 0.5) / SH_C0
    for i in range(3):
        col = new_vertex[f"f_dc_{i}"].copy()
        col[idx] = new_dc[:, i].astype(col.dtype)
        new_vertex[f"f_dc_{i}"] = col

    out_path = run / (args.out or "gaussians_scene_harm.ply")
    PlyData([PlyElement.describe(new_vertex, "vertex")], text=False).write(str(out_path))
    report = {
        "ply_in": args.ply, "out": out_path.name,
        "method": args.method, "lam": args.lam, "strength": args.strength,
        "anchor": args.anchor, "anchor_eff": float(anchor_eff),
        "env_strength": args.env_strength, "env_strength_eff": float(env_strength_eff),
        "adapt_factor": float(adapt), "adaptive": not args.no_adaptive,
        "tau": args.tau, "seam_before": seam0, "seam_after": seam1,
        "core": args.core, "edge": args.edge, "env_ring": args.env_ring,
        "luma_factor": args.luma_factor,
        "radius": args.radius, "n_touched": int(len(idx)),
    }
    (run / "harmonize_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"写出 {out_path}")


if __name__ == "__main__":
    main()
