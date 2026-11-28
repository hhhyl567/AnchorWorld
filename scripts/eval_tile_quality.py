"""eval_tile_quality —— 每 tile 的质量 metric，跨 run 回归用。

Metrics（Build9 版）：
1. tile 内 gaussian 数量、xyz range、average scale/opacity
2. per-tile timing + K 分布 histogram（读 debug/per_tile_log.json）
3. morph tile 与其活跃 anchor 的 solo.ply 比较：xyz centroid drift、bbox 体积比
   —— 若一个 K=4 morph tile 的 centroid 落在 4 个 anchor solo centroid 的凸
   包外，或点数少于 1/3 * min(anchors)，是 collapse 的粗信号
4. tile 边界 LPIPS（Phase 1g 用；本脚本不做）

依赖：`plyfile`（必需）、`numpy`（必需）。不再依赖 CLIP。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

# Build20: reuse core.quality_gates.evaluate_report so eval_report.json carries a
# gate_verdict block. Adding sys.path hack because scripts/ isn't installed as
# a package; matches how other scripts in this dir import core.*.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.quality_gates import evaluate_report, load_gate_config  # noqa: E402
from core.quality_baselines import (  # noqa: E402
    compare_to_baseline,
    load_baseline_config,
)


def analyze_ply(ply_path: str) -> dict:
    from plyfile import PlyData

    ply = PlyData.read(ply_path)
    v = ply["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1)
    scales = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1)
    return {
        "num_points": int(xyz.shape[0]),
        "xyz_min": xyz.min(axis=0).tolist(),
        "xyz_max": xyz.max(axis=0).tolist(),
        "xyz_centroid": xyz.mean(axis=0).tolist(),
        "bbox_volume": float(np.prod(xyz.max(axis=0) - xyz.min(axis=0))),
        "avg_scale_log": float(scales.mean()),
        "avg_opacity_logit": float(v["opacity"].mean()),
    }


def _load_solo_stats(out_dir: str, anchor_ids: list[str]) -> dict[str, dict]:
    solo = {}
    for aid in anchor_ids:
        p = os.path.join(out_dir, "cache", aid, "solo.ply")
        if os.path.exists(p):
            solo[aid] = analyze_ply(p)
    return solo


def _load_per_tile_log(out_dir: str) -> dict[tuple[int, int], dict]:
    log_path = os.path.join(out_dir, "debug", "per_tile_log.json")
    result = {}
    if not os.path.exists(log_path):
        return result
    with open(log_path) as f:
        raw = json.load(f)
    for row in raw:
        # tile string is "(x,y)"
        tag = row["tile"].strip("()")
        x, y = [int(z) for z in tag.split(",")]
        result[(x, y)] = row
    return result


def _morph_signals(tile_info: dict, log_row: dict | None, solo_stats: dict[str, dict]) -> dict:
    """针对 morph tile 出一个粗 quality signal。

    - 若 K=1 或 reused_solo=True，返回 {"kind": "anchor"}。
    - 否则计算：
      * centroid_drift = tile.centroid 与 (加权 anchor solo centroid) 的欧距
      * bbox_ratio = tile.bbox_volume / max(active anchor bbox_volume)
      * pointcount_ratio = tile.num_points / min(active anchor num_points)
    """
    if log_row is None:
        return {"kind": "unknown"}
    weights = log_row.get("weights_active", {})
    active = {k: v for k, v in weights.items() if v > 1e-6 and k in solo_stats}
    if len(active) <= 1 or log_row.get("reused_solo"):
        return {"kind": "anchor", "active_anchors": list(active.keys())}
    # Weighted anchor centroid
    total_w = sum(active.values())
    exp_centroid = np.zeros(3)
    max_bbox = 0.0
    min_points = float("inf")
    for aid, w in active.items():
        s = solo_stats[aid]
        exp_centroid += (w / total_w) * np.array(s["xyz_centroid"])
        max_bbox = max(max_bbox, s["bbox_volume"])
        min_points = min(min_points, s["num_points"])
    tile_centroid = np.array(tile_info["xyz_centroid"])
    drift = float(np.linalg.norm(tile_centroid - exp_centroid))
    return {
        "kind": "morph",
        "K": len(active),
        "active_anchors": list(active.keys()),
        "centroid_drift": drift,
        "bbox_ratio": tile_info["bbox_volume"] / max_bbox if max_bbox > 0 else None,
        "pointcount_ratio": tile_info["num_points"] / min_points if min_points > 0 else None,
    }


def _seam_metric(scene_ply_path: str, grid_shape: tuple[int, int], tile_span: float = 1.0,
                  band_frac: float = 0.10) -> dict:
    """量化 tile 边界处的 opacity 羽化程度。

    对 W×H 网格,每条内部 x=const / z=const 平面(共 (W-1) + (H-1) 条)取
    ±band_frac*tile_span 带内的点,统计其 opacity logit 均值。若 blend_wrapper
    开了 edge_fade,该均值应显著低于全场景 opacity 均值 →
    "seam_delta" = seam_opacity_mean - global_opacity_mean 越负越"羽化"。

    TRELLIS 输出的 opacity logit 里会混入 +inf(sigmoid 后 = 1.0 完全不透明)。
    对 mean 造成污染,所以指标统一走**中位数**;绝对值也用 clip(-30, 30) 消除 inf。

    返回:
        {mean_seam_opacity, mean_global_opacity, seam_delta_median, ...}
    """
    from plyfile import PlyData

    if not os.path.exists(scene_ply_path):
        return {"missing": True}

    W, H = grid_shape
    ply = PlyData.read(scene_ply_path)
    v = ply["vertex"]
    xs = np.asarray(v["x"], dtype=np.float32)
    zs = np.asarray(v["z"], dtype=np.float32)
    ops = np.asarray(v["opacity"], dtype=np.float32)
    # +inf 常来自 TRELLIS 直接的 anchor tile(不透明) —— clip 到有意义的范围
    ops = np.clip(ops, -30.0, 30.0)
    if xs.size == 0:
        return {"missing": True}

    cx = (W - 1) / 2
    cy = (H - 1) / 2
    band = band_frac * tile_span
    seam_mask = np.zeros_like(xs, dtype=bool)
    for i in range(W - 1):
        plane_x = (i - cx) * tile_span + tile_span / 2.0
        seam_mask |= np.abs(xs - plane_x) < band
    for j in range(H - 1):
        plane_z = (j - cy) * tile_span + tile_span / 2.0
        seam_mask |= np.abs(zs - plane_z) < band

    global_median = float(np.median(ops))
    global_mean = float(np.mean(ops))
    seam_pts = int(seam_mask.sum())
    if seam_pts == 0:
        return {
            "num_seam_points": 0,
            "num_total_points": int(xs.size),
            "median_global_opacity": global_median,
            "note": "no points fell in seam band",
        }
    seam_ops = ops[seam_mask]
    seam_median = float(np.median(seam_ops))
    return {
        "num_seam_points": seam_pts,
        "num_total_points": int(xs.size),
        "median_seam_opacity": seam_median,
        "median_global_opacity": global_median,
        "seam_delta_median": seam_median - global_median,  # 更负 = seam 更半透明
        "mean_seam_opacity": float(np.mean(seam_ops)),
        "mean_global_opacity": global_mean,
        "band_frac": band_frac,
    }


def evaluate_run(out_dir: str, grid_shape: tuple[int, int], tile_span: float = 1.0,
                 gate_config_path: str | None = None,
                 baseline_config_path: str | None = None) -> dict:
    W, H = grid_shape
    per_tile_log = _load_per_tile_log(out_dir)
    # discover anchor_ids from cache/ dir
    cache_dir = os.path.join(out_dir, "cache")
    anchor_ids = sorted([d for d in os.listdir(cache_dir) if os.path.isdir(os.path.join(cache_dir, d))]) \
        if os.path.isdir(cache_dir) else []
    solo_stats = _load_solo_stats(out_dir, anchor_ids)

    per_tile = []
    k_hist: Counter = Counter()
    timing_by_k: dict[int, list[float]] = {}
    for y in range(H):
        for x in range(W):
            tile_dir = os.path.join(out_dir, f"{x},{y}")
            ply = os.path.join(tile_dir, "mesh.ply")
            row: dict = {"x": x, "y": y}
            if not os.path.exists(ply):
                row["missing"] = True
                per_tile.append(row)
                continue
            info = analyze_ply(ply)
            row.update(info)
            log_row = per_tile_log.get((x, y))
            if log_row is not None:
                row["elapsed_s"] = log_row["elapsed_s"]
                row["reused_solo"] = log_row["reused_solo"]
                row["weights_active"] = log_row["weights_active"]
                K = len([w for w in log_row["weights_active"].values() if w > 1e-6])
                row["K"] = K
                k_hist[K] += 1
                timing_by_k.setdefault(K, []).append(log_row["elapsed_s"])
            row["morph_signals"] = _morph_signals(info, log_row, solo_stats)
            per_tile.append(row)

    timing_summary = {
        f"K={k}": {
            "count": len(v),
            "mean_s": float(np.mean(v)),
            "min_s": float(np.min(v)),
            "max_s": float(np.max(v)),
        }
        for k, v in sorted(timing_by_k.items())
    }

    morph_rows = [r for r in per_tile if r.get("morph_signals", {}).get("kind") == "morph"]
    if morph_rows:
        drifts = [r["morph_signals"]["centroid_drift"] for r in morph_rows]
        pcr = [r["morph_signals"]["pointcount_ratio"] for r in morph_rows if r["morph_signals"].get("pointcount_ratio")]
        morph_summary = {
            "num_morph_tiles": len(morph_rows),
            "centroid_drift_mean": float(np.mean(drifts)),
            "centroid_drift_max": float(np.max(drifts)),
            "pointcount_ratio_min": float(np.min(pcr)) if pcr else None,
            "pointcount_ratio_mean": float(np.mean(pcr)) if pcr else None,
        }
    else:
        morph_summary = {"num_morph_tiles": 0}

    scene_ply = os.path.join(out_dir, "gaussians_scene.ply")
    seam_signals = _seam_metric(scene_ply, (W, H), tile_span=tile_span) if os.path.exists(scene_ply) else {"missing": True}

    report = {
        "grid": [W, H],
        "anchor_ids": anchor_ids,
        "solo_stats": solo_stats,
        "k_histogram": dict(k_hist),
        "timing_by_k": timing_summary,
        "morph_summary": morph_summary,
        "seam_signals": seam_signals,
        "per_tile": per_tile,
        "total_points": sum(t.get("num_points", 0) for t in per_tile),
    }

    # Build20: attach gate verdict so downstream (gallery, CI check) can read
    # a single pass/warn/fail per scene without re-implementing thresholds.
    if gate_config_path is None:
        gate_config_path = str(_REPO_ROOT / "configs" / "quality_gates.json")
    gate_cfg = load_gate_config(gate_config_path)
    scene_name = os.path.basename(os.path.normpath(out_dir))
    verdict = evaluate_report(scene_name, report, gate_cfg)
    report["gate_verdict"] = verdict.to_dict()

    # Build21: baseline diff on top of the absolute gate. Catches slow drifts
    # (e.g. drift 0.031 → 0.078 — still under gate warn 0.05, but 2.5× baseline).
    if baseline_config_path is None:
        baseline_config_path = str(_REPO_ROOT / "configs" / "quality_baselines.json")
    baseline_cfg = load_baseline_config(baseline_config_path)
    bverdict = compare_to_baseline(scene_name, report, baseline_cfg, gate_cfg)
    report["baseline_verdict"] = bverdict.to_dict()

    with open(os.path.join(out_dir, "eval_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"[eval] wrote {out_dir}/eval_report.json")
    print(f"[eval] K-histogram: {dict(k_hist)}")
    print(f"[eval] timing by K: {timing_summary}")
    print(f"[eval] morph summary: {morph_summary}")
    print(f"[eval] seam signals: {seam_signals}")
    print(f"[eval] total points: {report['total_points']:,}")
    print(f"[eval] gate verdict: {verdict.status} "
          f"(pass={verdict.n_pass} warn={verdict.n_warn} fail={verdict.n_fail} "
          f"skip={verdict.n_skip} missing={verdict.n_missing})")
    print(f"[eval] baseline: {bverdict.status} "
          f"(ok={bverdict.n_ok} warn={bverdict.n_warn} regress={bverdict.n_regress} "
          f"improve={bverdict.n_improve} missing={bverdict.n_missing} "
          f"skip={bverdict.n_skip})")
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="build_world 的输出目录")
    p.add_argument("--w", type=int, required=True)
    p.add_argument("--h", type=int, required=True)
    p.add_argument("--tile-span", type=float, default=1.0)
    p.add_argument("--gate-config", default=None,
                   help="path to quality_gates.json (default: configs/quality_gates.json)")
    p.add_argument("--baseline-config", default=None,
                   help="path to quality_baselines.json (default: configs/quality_baselines.json)")
    args = p.parse_args()
    evaluate_run(args.out, (args.w, args.h), tile_span=args.tile_span,
                 gate_config_path=args.gate_config,
                 baseline_config_path=args.baseline_config)


if __name__ == "__main__":
    main()
