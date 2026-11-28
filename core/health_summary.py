"""health_summary —— gallery / CLI 用的 gate + baseline 汇总。

Build26 加。前几 Build 把单场景的 gate ✓/⚠/✗ 和 baseline Δ chip 都上到卡片里
了,但整盘看下来"这次跑一共多少 pass / warn / regress"还得手动数。这里出一
个纯函数:输入 gallery manifest scenes 或 baseline_history 快照,返回按维度合
计,build_gallery 顶部 banner 直接吐、baseline_trend --summary 一行一 snapshot。

设计:
- 无 IO、无 pandas。输入是 python 结构(manifest cards / HistorySnapshot 列
  表),输出是普通 dict,直接进 manifest.json / JSON stdout。
- gate / baseline 各自的 status 字段用 quality_gates / quality_baselines 已定
  义的字符串。列不齐全 ≠ 报错,静默计入 `unknown`。
- worst 列表(regress / fail 场景)按 rank 排序,便于 UI 顶部飘红。
"""

from __future__ import annotations

from typing import Iterable, Optional


# Gate 状态严重程度排名(和 build_gallery._pick_worst_check 对齐)。
_GATE_RANK = {"fail": 3, "warn": 2, "skip": 0, "pass": 0, "missing": -1}
# Baseline 状态排名(和 quality_baselines._STATUS_RANK 相似,但 UI 消费需要
# "regress > warn > improve > ok" 的直觉,不用带 missing_current)。
_BASE_RANK = {
    "regress": 4, "warn": 3,
    "missing_baseline": 2, "missing_current": 2,
    "improve": 1, "ok": 0, "skip": -1,
}


def _gate_status(scene: dict) -> Optional[str]:
    gv = ((scene.get("eval_summary") or {}).get("gate_verdict") or {})
    return gv.get("status")


def _baseline_status(scene: dict) -> Optional[str]:
    bv = ((scene.get("eval_summary") or {}).get("baseline_verdict") or {})
    return bv.get("status")


def summarize_manifest(scenes: Iterable[dict]) -> dict:
    """Aggregate gate + baseline verdicts across gallery scenes.

    `scenes` 是 manifest["scenes"](或 discover_scenes 出来的 dataclass 转 dict
    列表)。每张卡上的 `eval_summary.gate_verdict.status` /
    `eval_summary.baseline_verdict.status` 决定归到哪个桶;缺失字段 → 不归任何桶
    但会计入 `n_unknown`。

    Returns:
        {
          "n_scenes": int,
          "gate": {"pass": N, "warn": N, "fail": N, "skip": N,
                   "missing": N, "unknown": N},
          "baseline": {"ok": N, "warn": N, "regress": N, "improve": N,
                       "missing_baseline": N, "missing_current": N,
                       "skip": N, "unknown": N},
          "gate_worst": [{name, status, metric?, value?, reason?}, ...],
          "baseline_worst": [{name, status, metric?, delta?, ...}, ...],
        }

    worst 列表最多列 5 个,按 rank 降序 + 场景名字典序,足够 banner 呼出。
    """
    scenes = list(scenes or [])
    gate_counts = {"pass": 0, "warn": 0, "fail": 0, "skip": 0,
                   "missing": 0, "unknown": 0}
    base_counts = {"ok": 0, "warn": 0, "regress": 0, "improve": 0,
                   "missing_baseline": 0, "missing_current": 0,
                   "skip": 0, "unknown": 0}
    gate_worst: list[dict] = []
    base_worst: list[dict] = []

    for card in scenes:
        name = card.get("name") or "?"
        gstat = _gate_status(card)
        bstat = _baseline_status(card)
        if gstat in gate_counts:
            gate_counts[gstat] += 1
        elif gstat is None:
            # scene without eval_summary/gate_verdict — count as unknown so the
            # banner shows "unknown 1" rather than silently dropping cards.
            gate_counts["unknown"] += 1
        else:
            gate_counts["unknown"] += 1
        if bstat in base_counts:
            base_counts[bstat] += 1
        elif bstat is None:
            base_counts["unknown"] += 1
        else:
            base_counts["unknown"] += 1

        if _GATE_RANK.get(gstat or "", -1) >= 2:  # warn / fail only
            worst = (card.get("eval_summary") or {}).get("gate_worst") or {}
            gate_worst.append({
                "name": name,
                "status": gstat,
                "metric": worst.get("metric"),
                "value": worst.get("value"),
                "reason": worst.get("reason"),
            })
        if _BASE_RANK.get(bstat or "", -1) >= 3:  # warn / regress only
            bworst = (card.get("eval_summary") or {}).get("baseline_worst") or {}
            base_worst.append({
                "name": name,
                "status": bstat,
                "metric": bworst.get("metric"),
                "baseline": bworst.get("baseline"),
                "current": bworst.get("current"),
                "delta": bworst.get("delta"),
                "rel_delta": bworst.get("rel_delta"),
            })

    # Build27: within the same status bucket, order by regression magnitude so
    # the banner surfaces the *worst* regressor first — status rank alone leaves
    # ties in alphabetical order, which hides a 5× regress behind a 1.01× one.
    # Gate metrics don't ship an authoritative "how bad" number (each check has
    # its own units), so we fall back to the raw value; baseline verdicts carry
    # rel_delta / delta directly.
    def _gate_magnitude(w: dict) -> float:
        v = w.get("value")
        try:
            return abs(float(v))
        except (TypeError, ValueError):
            return 0.0

    def _base_magnitude(w: dict) -> float:
        # Prefer rel_delta (unit-free) so we don't compare seam_delta (~1e0)
        # against pointcount_ratio (~1e-1) on absolute scale.
        rel = w.get("rel_delta")
        if isinstance(rel, (int, float)):
            return abs(float(rel))
        d = w.get("delta")
        try:
            return abs(float(d))
        except (TypeError, ValueError):
            return 0.0

    def _rank_gate(w: dict) -> tuple:
        return (
            -_GATE_RANK.get(w["status"] or "", 0),
            -_gate_magnitude(w),
            w["name"],
        )

    def _rank_base(w: dict) -> tuple:
        return (
            -_BASE_RANK.get(w["status"] or "", 0),
            -_base_magnitude(w),
            w["name"],
        )

    gate_worst.sort(key=_rank_gate)
    base_worst.sort(key=_rank_base)

    return {
        "n_scenes": len(scenes),
        "gate": gate_counts,
        "baseline": base_counts,
        "gate_worst": gate_worst[:5],
        "baseline_worst": base_worst[:5],
    }


def overall_gate_status(summary: dict) -> str:
    """One-word rollup: fail if any gate failed, warn if any warned, else pass.

    Used by gallery banner + baseline_trend CLI. `skip` 不算,单场景全 skip
    的 baseline 也不影响这里。
    """
    g = summary.get("gate") or {}
    if g.get("fail", 0) > 0:
        return "fail"
    if g.get("warn", 0) > 0:
        return "warn"
    if g.get("pass", 0) > 0:
        return "pass"
    return "skip"


def overall_baseline_status(summary: dict) -> str:
    """One-word rollup for baseline delta: regress > warn > improve > ok."""
    b = summary.get("baseline") or {}
    if b.get("regress", 0) > 0:
        return "regress"
    if b.get("warn", 0) > 0:
        return "warn"
    if b.get("ok", 0) > 0 or b.get("improve", 0) > 0:
        return "improve" if b.get("improve", 0) and not b.get("ok", 0) else "ok"
    return "skip"


# ---------------------------------------------------------------------------
# baseline history summary
# ---------------------------------------------------------------------------


def summarize_history(history: list) -> list[dict]:
    """Per-snapshot rollup used by `baseline_trend.py --summary`.

    Returns one row per snapshot with:
        {build_tag, iso, is_current, n_scenes, n_metrics, n_scenes_pass,
         n_scenes_skip, path}

    `n_metrics` = 每个 scene 里数值 metric 的总数(合到一个数,方便对比 build
    间"是不是漏跑了 metric")。gate_status 是场景里存的字符串。
    """
    rows: list[dict] = []
    for snap in history or []:
        n_scenes = len(snap.scenes)
        n_metrics = 0
        n_pass = 0
        n_skip = 0
        for scene_name, sd in snap.scenes.items():
            if not isinstance(sd, dict):
                continue
            gs = sd.get("gate_status")
            if gs == "pass":
                n_pass += 1
            elif gs == "skip":
                n_skip += 1
            for k, v in sd.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    n_metrics += 1
        rows.append({
            "build_tag": snap.build_tag,
            "iso": snap.iso,
            "timestamp": snap.timestamp,
            "is_current": snap.is_current,
            "path": str(snap.path),
            "n_scenes": n_scenes,
            "n_metrics": n_metrics,
            "n_scenes_pass": n_pass,
            "n_scenes_skip": n_skip,
        })
    return rows


__all__ = [
    "summarize_manifest",
    "summarize_history",
    "overall_gate_status",
    "overall_baseline_status",
]
