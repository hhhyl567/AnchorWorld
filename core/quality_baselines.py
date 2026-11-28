"""quality_baselines —— eval_report metric 与 Build 快照 baseline 的 delta 检测。

Build21 起用。补 [[quality_gates]] 的短板:门禁只挡"变糟到超出安全带"的
硬回归(drift > 0.08),挡不住"从 0.031 悄悄漂到 0.078"这类慢滑坡(还在
warn 之下,但相对 baseline 已经翻倍)。

设计:
- 只依赖 stdlib,与 quality_gates.py 对齐。
- Metric key 用点号路径("morph_summary.centroid_drift_mean"),复用
  quality_gates.py 的 `_get_dotted`。缺 current → missing;缺 baseline →
  missing_baseline;都缺 → 静默略过。
- 容忍度混合式:`tol = max(abs_tol, rel_tol * |baseline|)`
  - `|delta| ≤ tol`                → ok
  - `tol < |delta| ≤ regress_mult * tol` → warn
  - `|delta| > regress_mult * tol` → regress
- 方向从 `quality_gates.json` 里同名 metric 推:
  - 只 `*_above` (drift/seam_delta):变大 = 变差 → 变小算 improve
  - 只 `*_below` (pointcount_ratio_min):变小 = 变差 → 变大算 improve
  - 双向都有 (pointcount_ratio_mean):任何方向偏离 baseline 都算 regress
  - 都没有(新 metric):中性 —— 报 delta 但不 regress
- Per-scene `_skip_all` (gate 里 one_tile/ui_smoke):baseline 也整场景 skip。
- Per-scene 单条 `_skip` (morph_1x3.seam_signals):对应 metric skip。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Optional, Union

from core.quality_gates import _get_dotted  # 复用点号路径查找


# ---------------------------------------------------------------------------
# public dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BaselineDelta:
    """单条 metric 的 baseline 对比结果。"""

    metric: str
    baseline: Optional[float]
    current: Optional[float]
    delta: Optional[float]        # current - baseline
    rel_delta: Optional[float]    # (current - baseline) / |baseline|; None if baseline≈0
    status: str  # ok | warn | regress | improve | missing_baseline | missing_current | skip
    direction: str = "neutral"    # higher_worse | lower_worse | both | neutral
    tol: Optional[float] = None   # 阈值,便于调试
    reason: str = ""
    # Build23: which config layer supplied each of the three tol knobs. One of
    # "kwarg" | "scene" | "per_metric" | "default" | "fallback". Only populated
    # for real scored deltas (skip / missing_* leave it as None). Lets the
    # gallery tooltip and check_quality_gates --json surface *why* a metric was
    # judged under a particular tol without users diving into configs by hand.
    tol_source: Optional[dict] = None


@dataclass
class BaselineVerdict:
    """一个场景整体的 baseline 裁决。"""

    scene: str
    status: str  # ok | warn | regress | missing_baseline | skip
    deltas: list[BaselineDelta] = field(default_factory=list)
    worst: Optional[BaselineDelta] = None
    n_ok: int = 0
    n_warn: int = 0
    n_regress: int = 0
    n_improve: int = 0
    n_missing: int = 0
    n_skip: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# direction inference
# ---------------------------------------------------------------------------


def _direction_from_gate(gate_rule: Optional[dict]) -> str:
    """quality_gates.json 里一条规则 → 回归方向。

    规则里含 `*_above` = 变大更糟;含 `*_below` = 变小更糟;两者都在 = 双向。
    """
    if not gate_rule:
        return "neutral"
    has_above = "warn_above" in gate_rule or "fail_above" in gate_rule
    has_below = "warn_below" in gate_rule or "fail_below" in gate_rule
    if has_above and has_below:
        return "both"
    if has_above:
        return "higher_worse"
    if has_below:
        return "lower_worse"
    return "neutral"


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------


_STATUS_RANK = {
    "regress": 4,
    "warn": 3,
    "missing_baseline": 2,
    "missing_current": 2,
    "improve": 1,
    "ok": 0,
    "skip": -1,
}


def _score_delta(delta: float, tol: float, regress_mult: float,
                 direction: str) -> tuple[str, str]:
    """给出 (status, reason)。direction 决定是否把"更好"的偏移压成 improve。"""
    abs_d = abs(delta)
    if abs_d <= tol:
        return "ok", ""

    # 判断是不是变糟的方向
    worse = False
    if direction == "both":
        worse = True
    elif direction == "higher_worse":
        worse = delta > 0
    elif direction == "lower_worse":
        worse = delta < 0
    else:  # neutral —— 报告但不 regress
        worse = False

    if not worse:
        return "improve", f"|Δ|={abs_d:.4g} but toward gate=safe side"

    if abs_d > regress_mult * tol:
        return "regress", f"|Δ|={abs_d:.4g} > regress_mult({regress_mult})×tol({tol:.4g})"
    return "warn", f"|Δ|={abs_d:.4g} > tol({tol:.4g})"


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


def _resolve_metric_tol(metric: str,
                        tol_cfg: dict,
                        scene_gate_rules: dict,
                        *,
                        abs_override: Optional[float],
                        rel_override: Optional[float],
                        rmult_override: Optional[float],
                        with_source: bool = False):
    """Resolve (abs_tol, rel_tol, regress_mult) for one metric.

    Precedence, highest first:
      1. explicit function kwargs (`abs_override` etc.)                → "kwarg"
      2. per-scene per-metric override:                                → "scene"
         `per_scene[scene][metric]._baseline_tol = {abs_tol?, rel_tol?, regress_mult?}`
      3. global per-metric override:                                   → "per_metric"
         `baseline_tolerance.per_metric[metric] = {...}`
      4. global default in `baseline_tolerance`                        → "default"
         (abs_tol / rel_tol / regress_mult)
      5. hardcoded fallback (0.01 / 0.20 / 2.5)                        → "fallback"

    Any of 2/3 may be *partial* — missing keys fall through to the next layer.

    With `with_source=True` returns a 4-tuple whose last item is
    ``{"abs_tol": <layer>, "rel_tol": <layer>, "regress_mult": <layer>}``
    naming which layer supplied each of the three knobs. Kept off by default
    to preserve the pre-Build23 3-tuple signature that tests import.
    """
    default_abs_key = "abs_tol" in tol_cfg
    default_rel_key = "rel_tol" in tol_cfg
    default_rmult_key = "regress_mult" in tol_cfg
    default_abs = float(tol_cfg.get("abs_tol", 0.01))
    default_rel = float(tol_cfg.get("rel_tol", 0.20))
    default_rmult = float(tol_cfg.get("regress_mult", 2.5))

    global_per_metric = (tol_cfg.get("per_metric") or {}).get(metric) or {}
    scene_metric_rule = scene_gate_rules.get(metric) or {}
    scene_per_metric = scene_metric_rule.get("_baseline_tol") or {}

    def pick(key: str, fallback: float, fallback_source: str) -> tuple[float, str]:
        # Walk layers scene → per_metric; first hit wins. On miss return the
        # fallback (default or hardcoded) with its own source tag.
        for layer, tag in ((scene_per_metric, "scene"),
                           (global_per_metric, "per_metric")):
            if key in layer:
                try:
                    return float(layer[key]), tag
                except (TypeError, ValueError):
                    pass
        return fallback, fallback_source

    abs_source = "kwarg" if abs_override is not None else None
    rel_source = "kwarg" if rel_override is not None else None
    rmult_source = "kwarg" if rmult_override is not None else None

    if abs_override is not None:
        abs_t = abs_override
    else:
        abs_t, abs_source = pick(
            "abs_tol", default_abs,
            "default" if default_abs_key else "fallback")
    if rel_override is not None:
        rel_t = rel_override
    else:
        rel_t, rel_source = pick(
            "rel_tol", default_rel,
            "default" if default_rel_key else "fallback")
    if rmult_override is not None:
        rmult = rmult_override
    else:
        rmult, rmult_source = pick(
            "regress_mult", default_rmult,
            "default" if default_rmult_key else "fallback")

    if with_source:
        return abs_t, rel_t, rmult, {
            "abs_tol": abs_source,
            "rel_tol": rel_source,
            "regress_mult": rmult_source,
        }
    return abs_t, rel_t, rmult


def compare_to_baseline(scene_name: str,
                        report: dict,
                        baseline_cfg: dict,
                        gate_cfg: Optional[dict] = None,
                        *,
                        abs_tol: Optional[float] = None,
                        rel_tol: Optional[float] = None,
                        regress_mult: Optional[float] = None) -> BaselineVerdict:
    """把 eval_report.json 的 dict 与 baseline 快照对比 → BaselineVerdict。

    公差优先级:显式参数 > per-scene per-metric override > 全局 per-metric
    override > gate_cfg 顶层 `baseline_tolerance` 默认。
    方向从 gate_cfg.default[metric] 推;per_scene 的 `_skip_all`/`_skip` 生效。
    """
    gate_cfg = gate_cfg or {}
    tol_cfg = gate_cfg.get("baseline_tolerance") or {}

    scene_gate_rules = (gate_cfg.get("per_scene") or {}).get(scene_name) or {}

    scenes = baseline_cfg.get("scenes") or {}
    scene_base = scenes.get(scene_name)

    # 整场景 gate skip → baseline 也 skip
    if scene_gate_rules.get("_skip_all"):
        return BaselineVerdict(scene=scene_name, status="skip", n_skip=1)

    if scene_base is None:
        # 场景在 baseline 里根本没有;不算 regress,只作提示
        return BaselineVerdict(scene=scene_name, status="missing_baseline",
                               n_missing=1)

    # 决定要检查哪些 metric:baseline 里出现过的 key 全部检查,再加上 gate
    # default 里的 key(万一 baseline 漏记也提示 missing_baseline)。
    gate_defaults = gate_cfg.get("default") or {}
    metric_keys = set(gate_defaults.keys())
    for k in scene_base.keys():
        # 只跑数值型 metric;数组(grid)、字符串(gate_status)略过
        v = scene_base[k]
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            metric_keys.add(k)

    deltas: list[BaselineDelta] = []
    counters = {"ok": 0, "warn": 0, "regress": 0, "improve": 0,
                "missing": 0, "skip": 0}

    for metric in sorted(metric_keys):
        # per-scene single-metric skip(如 morph_1x3 的 seam)
        per_metric_rule = scene_gate_rules.get(metric) or {}
        if per_metric_rule.get("_skip"):
            deltas.append(BaselineDelta(metric=metric, baseline=None,
                                        current=None, delta=None, rel_delta=None,
                                        status="skip",
                                        reason=per_metric_rule.get("_reason", "")))
            counters["skip"] += 1
            continue

        base_val = scene_base.get(metric)
        cur_val = _get_dotted(report, metric)

        # 类型收拢:baseline 可能是 int/float,current 从 _get_dotted 里出来
        # 已经是 float 或 None。
        if base_val is not None:
            try:
                base_val = float(base_val)
            except (TypeError, ValueError):
                base_val = None

        if base_val is None and cur_val is None:
            # 两边都没有 —— 不添加噪音,只是跳过
            continue

        if base_val is None:
            deltas.append(BaselineDelta(metric=metric, baseline=None,
                                        current=cur_val, delta=None,
                                        rel_delta=None,
                                        status="missing_baseline",
                                        direction=_direction_from_gate(
                                            gate_defaults.get(metric))))
            counters["missing"] += 1
            continue

        if cur_val is None:
            deltas.append(BaselineDelta(metric=metric, baseline=base_val,
                                        current=None, delta=None,
                                        rel_delta=None,
                                        status="missing_current",
                                        direction=_direction_from_gate(
                                            gate_defaults.get(metric))))
            counters["missing"] += 1
            continue

        delta = cur_val - base_val
        rel = None
        if abs(base_val) > 1e-9:
            rel = delta / abs(base_val)
        abs_t, rel_t, rmult, tol_source = _resolve_metric_tol(
            metric, tol_cfg, scene_gate_rules,
            abs_override=abs_tol, rel_override=rel_tol,
            rmult_override=regress_mult,
            with_source=True,
        )
        tol = max(abs_t, rel_t * abs(base_val))
        direction = _direction_from_gate(gate_defaults.get(metric))
        status, reason = _score_delta(delta, tol, rmult, direction)
        deltas.append(BaselineDelta(
            metric=metric, baseline=base_val, current=cur_val,
            delta=delta, rel_delta=rel, status=status,
            direction=direction, tol=tol, reason=reason,
            tol_source=tol_source,
        ))
        counters[status] = counters.get(status, 0) + 1

    # overall
    overall = "ok"
    if counters["regress"]:
        overall = "regress"
    elif counters["warn"]:
        overall = "warn"
    elif counters["ok"] == 0 and (counters["missing"] or counters["skip"]):
        # 全是 missing/skip → 没什么可说;当 skip
        overall = "skip"

    # worst = 最高 rank 且 status ∈ {regress,warn,improve,missing_*}(不选 ok)
    worst = None
    worst_rank = -99
    for d in deltas:
        r = _STATUS_RANK.get(d.status, -99)
        if r <= 0:  # skip / ok / unknown
            continue
        if r > worst_rank:
            worst_rank = r
            worst = d

    return BaselineVerdict(
        scene=scene_name, status=overall, deltas=deltas, worst=worst,
        n_ok=counters["ok"], n_warn=counters["warn"],
        n_regress=counters["regress"], n_improve=counters["improve"],
        n_missing=counters["missing"], n_skip=counters["skip"],
    )


def load_baseline_config(path: Union[str, Path]) -> dict:
    """读 configs/quality_baselines.json。允许缺失(返回空 scenes,不炸)。"""
    p = Path(path)
    if not p.exists():
        return {"scenes": {}}
    with p.open() as f:
        return json.load(f)


__all__ = [
    "BaselineDelta",
    "BaselineVerdict",
    "compare_to_baseline",
    "load_baseline_config",
    "_resolve_metric_tol",
]
