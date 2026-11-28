"""solidify_band_surface：带芯主表面弱发射固化（输出后处理，无类特化）。

动机（2026-10-18 demo29 诊断）：下凹型在高大植被/锚点接缝段的水面弱发射比例
显著高于开阔段（62% vs 42% opacity<0.3），深色槽底透过稀薄表面形成斑驳。
弱发射是解码器对非自然表面的固有行为（ringfix 文档），生成期难以根除。

做法（Poisson-Boolean 视线覆盖模型）：
  带芯（w≥core_w）逐柱取「主表面层」= 柱内不透明（opacity>0.5）高斯 y 的
  p60 以上部分。一条随机视线被某根高斯截获的概率 = 其**顶视投影足迹**
  与柱截面积之比 p_i = A_fp/A_col，A_fp 由旋转后协方差的水平 2×2 边缘块
  行列式给出（竖直针状高斯 footprint 亚像素、扁片大——不能用两个最大 σ
  近似）。Poisson 近似下柱视线覆盖
      C_ray = 1 − exp(−Σ_i p_i·α_i)
  弱柱（Λ=Σp·α 小）求增益 g = −ln(1−基准)/Λ（闭式，≤max_gain、α≤cap）。
只改 opacity，不改颜色/几何/数量。

用法: python scripts/solidify_band_surface.py <run_dir>
      [--ply gaussians_scene_ringfix.ply] [--core-w 0.6] [--ratio 1.0]
      [--max-gain 3.0] [--cap 0.9]
产物: <run>/gaussians_scene_solid.ply
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

import sys

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

import render_tile_previews as rtp  # noqa: E402
import repair_band_ring as rbr  # noqa: E402
from core.topo_field import skeleton_distance_weights  # noqa: E402


def footprint_areas(quats, scales_log):
    """顶视投影足迹面积 A_fp = π·sqrt(det Σ_xz)，Σ=R diag(σ²) Rᵀ。

    quats: [N,4]（w,x,y,z，无需归一化）；scales_log: [N,3]（log σ）。
    竖直针状高斯的水平足迹由两个最小 σ 决定，扁片由两个最大 σ 决定——
    必须用完整旋转协方差的水平边缘块，不能用「两个最大 σ」近似。
    """
    q = np.asarray(quats, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w_, x_, y_, z_ = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R00 = 1 - 2 * (y_ * y_ + z_ * z_)
    R01 = 2 * (x_ * y_ - w_ * z_)
    R02 = 2 * (x_ * z_ + w_ * y_)
    R20 = 2 * (x_ * z_ - w_ * y_)
    R21 = 2 * (y_ * z_ + w_ * x_)
    R22 = 1 - 2 * (x_ * x_ + y_ * y_)
    s2 = np.exp(2.0 * np.asarray(scales_log, dtype=np.float64))
    S00 = R00**2 * s2[:, 0] + R01**2 * s2[:, 1] + R02**2 * s2[:, 2]
    S22 = R20**2 * s2[:, 0] + R21**2 * s2[:, 1] + R22**2 * s2[:, 2]
    S02 = R00 * R20 * s2[:, 0] + R01 * R21 * s2[:, 1] + R02 * R22 * s2[:, 2]
    det2 = np.maximum(S00 * S22 - S02**2, 1e-18)
    return np.pi * np.sqrt(det2)


def coverage_gain(lam, target, max_gain):
    """Poisson-Boolean 覆盖均衡的逐柱增益（闭式）。

    C(Λ) = 1−exp(−Λ)；求 g 使 C(g·Λ) = target ⇒ g = −ln(1−target)/Λ，
    截到 [1, max_gain]（已达到/超过基准的柱不提升）。
    """
    if 1.0 - np.exp(-lam) >= target:
        return 1.0
    return float(min(-np.log(1.0 - target) / max(lam, 1e-9), max_gain))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ply", default="gaussians_scene_ringfix.ply")
    ap.add_argument("--core-w", type=float, default=0.6)
    ap.add_argument("--ratio", type=float, default=1.0,
                    help="弱柱判据：柱表面质量 < 带芯基准×ratio")
    ap.add_argument("--max-gain", type=float, default=3.0, help="逐柱增益上限")
    ap.add_argument("--cap", type=float, default=0.9, help="opacity 提升上限")
    ap.add_argument("--out", default="", help="默认 gaussians_scene_solid.ply")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    fil = cfg["filaments"]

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

    vx = np.clip(np.rint((xyz[:, 0] - gm["x0"]) * vpu).astype(int), 0, W - 1)
    if gm["flip"]:
        vy = np.clip(np.rint((gm["z1"] - xyz[:, 2]) * vpu).astype(int), 0, H - 1)
    else:
        vy = np.clip(np.rint((xyz[:, 2] - gm["z0"]) * vpu).astype(int), 0, H - 1)

    v = ply["vertex"].data
    opa_logit = v["opacity"].astype(np.float64)
    opa = 1.0 / (1.0 + np.exp(-opa_logit))
    y = xyz[:, 1]
    core = wmap[vx, vy] >= args.core_w
    a_col = 1.0 / (vpu * vpu)                               # 柱截面积

    idx = np.where(core)[0]
    ci = vx[idx] * H + vy[idx]
    order = np.argsort(ci, kind="stable")
    sel = idx[order]
    ci_s, ys_s, op_s = ci[order], y[sel], opa[sel]

    # 顶视投影足迹面积（旋转协方差水平边缘块）
    q = np.stack([v[f"rot_{i}"].astype(np.float64)[sel] for i in range(4)], axis=1)
    s_log = np.stack([v[f"scale_{i}"].astype(np.float64)[sel] for i in range(3)], axis=1)
    a_fp = footprint_areas(q, s_log)
    p_hit = np.clip(a_fp / a_col, 0.0, 1.0)

    uniq, start = np.unique(ci_s, return_index=True)
    col_lam = {}    # 柱 → Λ = Σ p·α（层内）
    col_idx_layer = {}
    for u, s in zip(uniq, start):
        e = int(np.searchsorted(ci_s, u + 1))
        yy, oo = ys_s[s:e], op_s[s:e]
        solid = oo > 0.5
        if solid.sum() < 4:
            continue
        lev = np.percentile(yy[solid], 60)
        layer = yy >= lev
        if layer.sum() < 4:
            continue
        lam = float((p_hit[s:e][layer] * oo[layer]).sum())
        col_lam[u] = lam
        col_idx_layer[u] = sel[s:e][layer]

    if not col_lam:
        raise SystemExit("无有效带芯柱")
    cov = np.array([1.0 - np.exp(-l) for l in col_lam.values()])
    baseline = float(np.percentile(cov, 50))
    print(f"带芯柱 {len(col_lam)}，视线覆盖基准 p50={baseline:.3f}")

    # ---- 弱柱逐柱增益：g = −ln(1−基准)/Λ（闭式） ----
    new_opa = opa.copy()
    n_boost = n_col = 0
    target = min(baseline * args.ratio, 1.0 - 1e-3)
    for u, lam in col_lam.items():
        g = coverage_gain(lam, target, args.max_gain)
        if g <= 1.0:
            continue
        gi = col_idx_layer[u]
        a = new_opa[gi]
        boosted = np.minimum(a * g, args.cap)
        n_boost += int((boosted > a).sum())
        new_opa[gi] = boosted
        n_col += 1
    print(f"弱覆盖柱 {n_col}/{len(col_lam)}，增益提升表层高斯 {n_boost} 个"
          f"（max_gain={args.max_gain}，cap={args.cap}，目标覆盖 {target:.3f}）")

    new_vertex = v.copy()
    boosted = np.clip(new_opa, 1e-4, 1 - 1e-4)
    new_vertex["opacity"] = np.log(boosted / (1 - boosted)).astype(v["opacity"].dtype)

    out_path = run / (args.out or "gaussians_scene_solid.ply")
    PlyData([PlyElement.describe(new_vertex, "vertex")], text=False).write(str(out_path))
    print(f"写出 {out_path}")


if __name__ == "__main__":
    main()
