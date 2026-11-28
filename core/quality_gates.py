"""quality_gates —— 把 eval_report.json 的 metric 映射到 pass / warn / fail。

Build20 起用:调用点见 `scripts/eval_tile_quality.py::evaluate_run`(内嵌到
eval_report.json 的 `gate_verdict` 字段)和 `scripts/check_quality_gates.py`
(CI 门禁)。gallery 卡片读同一份 verdict 出 ✓/⚠/✗ chip。

设计:
- 只依赖 stdlib(json / dataclasses),tests 里能纯 CPU 造假 report 跑。
- Metric path 用点号分层("morph_summary.centroid_drift_mean"),对应
  eval_report.json 的嵌套 dict。缺失 = 静默跳过,不 fail。
- 一个 metric 最多同时定义 4 个阈值:{warn_above, fail_above, warn_below,
  fail_below}。多阈值同时命中 → 取最严格(fail > warn)。
- Per-scene override: `_skip_all` 直接把整场景跳过(one_tile / ui_smoke);
  `_skip` 单条 metric 跳过(morph_1x3 没有 interior seam)。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Optional, Union


# ---------------------------------------------------------------------------
# public dataclasses
# ---------------------------------------------------------------------------


@dataclass
class MetricCheck:
    """单条 metric 的评价结果。"""

    metric: str
    value: Optional[float]
    status: str  # "pass" | "warn" | "fail" | "skip" | "missing"
    threshold: Optional[dict] = None  # 触发的阈值(仅 warn/fail 时非 None)
    reason: str = ""


@dataclass
class GateVerdict:
    """一个场景整体的门禁裁决。"""

    scene: str
    status: str  # "pass" | "warn" | "fail" | "skip"
    checks: list[MetricCheck] = field(default_factory=list)
    n_pass: int = 0
    n_warn: int = 0
    n_fail: int = 0
    n_skip: int = 0
    n_missing: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        # dataclass asdict 递归会把 checks 也做成 dict list —— 这里已经是了
        return d


# ---------------------------------------------------------------------------
# lookup helpers
# ---------------------------------------------------------------------------


def _get_dotted(d: dict, path: str) -> Any:
    """`morph_summary.centroid_drift_mean` → d['morph_summary']['centroid_drift_mean']。

    缺失或类型错误 → 返回 None(missing);数字 → float。
    """
    cur: Any = d
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    if cur is None:
        return None
    try:
        return float(cur)
    except (TypeError, ValueError):
        return None


def _merge_rules(default: dict, override: Optional[dict]) -> dict:
    """`override` 里 `_skip: True` 消费掉这条 metric。其它 key merge。"""
    out = dict(default)
    if not override:
        return out
    if override.get("_skip"):
        return {"_skip": True}
    for k, v in override.items():
        if k.startswith("_"):
            continue
        out[k] = v
    return out


def _evaluate_metric(name: str, value: Optional[float], rules: dict) -> MetricCheck:
    """对单条 metric 应用规则。"""
    if rules.get("_skip"):
        return MetricCheck(metric=name, value=value, status="skip",
                           reason=rules.get("_reason", ""))
    if value is None:
        return MetricCheck(metric=name, value=None, status="missing")
    # 严格度顺序:fail > warn。一路检查 4 种阈值。
    triggered_status = "pass"
    triggered_threshold: Optional[dict] = None
    triggered_reason = ""

    def bump(status: str, thr_key: str, thr_val: float, op: str) -> None:
        nonlocal triggered_status, triggered_threshold, triggered_reason
        # only escalate; never downgrade
        rank = {"pass": 0, "warn": 1, "fail": 2}
        if rank[status] > rank[triggered_status]:
            triggered_status = status
            triggered_threshold = {thr_key: thr_val}
            triggered_reason = f"{value:.4f} {op} {thr_val}"

    if "fail_above" in rules and value > rules["fail_above"]:
        bump("fail", "fail_above", rules["fail_above"], ">")
    elif "warn_above" in rules and value > rules["warn_above"]:
        bump("warn", "warn_above", rules["warn_above"], ">")
    if "fail_below" in rules and value < rules["fail_below"]:
        bump("fail", "fail_below", rules["fail_below"], "<")
    elif "warn_below" in rules and value < rules["warn_below"]:
        bump("warn", "warn_below", rules["warn_below"], "<")

    return MetricCheck(metric=name, value=value, status=triggered_status,
                       threshold=triggered_threshold, reason=triggered_reason)


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


def evaluate_report(scene_name: str, report: dict, gate_cfg: dict) -> GateVerdict:
    """把 eval_report.json 的 dict + 门禁 config → GateVerdict。"""
    default_rules: dict = dict(gate_cfg.get("default", {}))
    scene_rules = (gate_cfg.get("per_scene") or {}).get(scene_name) or {}

    if scene_rules.get("_skip_all"):
        return GateVerdict(scene=scene_name, status="skip", n_skip=1)

    checks: list[MetricCheck] = []
    n_pass = n_warn = n_fail = n_skip = n_missing = 0
    for metric_name, base_rules in default_rules.items():
        override = scene_rules.get(metric_name)
        merged = _merge_rules(base_rules, override)
        value = _get_dotted(report, metric_name)
        check = _evaluate_metric(metric_name, value, merged)
        checks.append(check)
        if check.status == "pass":   n_pass += 1
        elif check.status == "warn": n_warn += 1
        elif check.status == "fail": n_fail += 1
        elif check.status == "skip": n_skip += 1
        elif check.status == "missing": n_missing += 1

    overall = "pass"
    if n_fail:   overall = "fail"
    elif n_warn: overall = "warn"
    elif n_pass == 0 and (n_skip or n_missing):
        # nothing to say; treat as skip so gallery doesn't spuriously flag
        overall = "skip"

    return GateVerdict(scene=scene_name, status=overall, checks=checks,
                       n_pass=n_pass, n_warn=n_warn, n_fail=n_fail,
                       n_skip=n_skip, n_missing=n_missing)


def load_gate_config(path: Union[str, Path]) -> dict:
    """读 configs/quality_gates.json。允许缺失(返回全 pass 空 config)。"""
    p = Path(path)
    if not p.exists():
        return {"default": {}, "per_scene": {}}
    with p.open() as f:
        return json.load(f)


__all__ = ["MetricCheck", "GateVerdict", "evaluate_report", "load_gate_config"]
