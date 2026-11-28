"""check_quality_gates.py —— 扫 outputs/,拿每个 scene 的 eval_report.json,
按 configs/quality_gates.json 出 pass/warn/fail 表格。

Build20 加。CI/回归线用:
    python scripts/check_quality_gates.py --outputs outputs
    echo $?   # 0 全通过 / 1 有 fail / 2 有 warn(仅 --strict 时)

flags:
  --outputs DIR       (默认 <repo>/outputs)
  --gate-config PATH  (默认 <repo>/configs/quality_gates.json)
  --strict            warn 也当 fail(exit 1)
  --json              以 JSON 输出所有 verdict,不打人类表格
  --scene NAME        只看某个 scene(可多次)

重跑 eval_tile_quality 后 eval_report.json 里就已经写了 gate_verdict;
本脚本主要作用是聚合+退出码,不重算 metric。若某 scene 的 verdict 缺失
(旧 report),会临时从 report 里评一次。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.quality_gates import evaluate_report, load_gate_config  # noqa: E402
from core.quality_baselines import (  # noqa: E402
    compare_to_baseline,
    load_baseline_config,
)


_COLOR = {
    "pass": "\033[32m",   # green
    "warn": "\033[33m",   # yellow
    "fail": "\033[31m",   # red
    "skip": "\033[90m",   # gray
    "ok":       "\033[32m",
    "regress":  "\033[31m",
    "improve":  "\033[36m",  # cyan
    "missing_baseline": "\033[90m",
}
_RESET = "\033[0m"
_ICON = {"pass": "✓", "warn": "⚠", "fail": "✗", "skip": "·"}
_BASE_ICON = {"ok": "=", "warn": "↑", "regress": "↑↑",
              "improve": "↓", "skip": "·", "missing_baseline": "?"}


def _fmt_status(status: str, tty: bool) -> str:
    icon = _ICON.get(status, "?")
    label = f"{icon} {status}"
    if tty:
        return f"{_COLOR.get(status, '')}{label}{_RESET}"
    return label


def _load_or_eval(scene_dir: Path, gate_cfg: dict,
                  baseline_cfg: Optional[dict] = None) -> Optional[dict]:
    report_path = scene_dir / "eval_report.json"
    if not report_path.exists():
        return None
    with report_path.open() as f:
        report = json.load(f)
    verdict = report.get("gate_verdict")
    if verdict is None:
        # older report — evaluate on the fly (do not mutate the file)
        verdict = evaluate_report(scene_dir.name, report, gate_cfg).to_dict()
    if baseline_cfg is not None:
        bv = report.get("baseline_verdict")
        if bv is None:
            bv = compare_to_baseline(scene_dir.name, report,
                                     baseline_cfg, gate_cfg).to_dict()
        verdict = dict(verdict)
        verdict["baseline_verdict"] = bv
    return verdict


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--outputs", default=str(_REPO_ROOT / "outputs"))
    p.add_argument("--gate-config", default=str(_REPO_ROOT / "configs" / "quality_gates.json"))
    p.add_argument("--strict", action="store_true",
                   help="treat warn as failure (exit 1 on any warn)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--scene", action="append", default=None,
                   help="restrict to one scene (repeatable)")
    p.add_argument("--baseline", action="store_true",
                   help="also diff each scene against configs/quality_baselines.json")
    p.add_argument("--baseline-config",
                   default=str(_REPO_ROOT / "configs" / "quality_baselines.json"),
                   help="path to quality_baselines.json (used with --baseline)")
    args = p.parse_args()

    outputs = Path(args.outputs)
    gate_cfg = load_gate_config(args.gate_config)
    baseline_cfg = load_baseline_config(args.baseline_config) if args.baseline else None

    scenes = []
    for scene_dir in sorted(outputs.iterdir()) if outputs.exists() else []:
        if not scene_dir.is_dir():
            continue
        if args.scene and scene_dir.name not in args.scene:
            continue
        if not (scene_dir / "eval_report.json").exists():
            continue
        verdict = _load_or_eval(scene_dir, gate_cfg, baseline_cfg)
        if verdict is None:
            continue
        scenes.append(verdict)

    if args.json:
        json.dump({"outputs": str(outputs), "gate_config": args.gate_config,
                   "baseline_config": args.baseline_config if args.baseline else None,
                   "scenes": scenes}, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        tty = sys.stdout.isatty()
        # header
        base_col = "  baseline   worst-Δ" if args.baseline else ""
        print(f"{'scene':<28} {'status':<10} pass warn fail skip miss   worst-metric{base_col}")
        print("-" * (90 + (30 if args.baseline else 0)))
        for v in scenes:
            worst = ""
            worst_status_rank = {"pass": 0, "warn": 1, "fail": 2, "skip": -1, "missing": -1}
            worst_check = None
            for c in v.get("checks", []):
                s = c.get("status")
                r = worst_status_rank.get(s, -1)
                if worst_check is None or r > worst_status_rank.get(worst_check["status"], -1):
                    worst_check = c
            if worst_check and worst_check["status"] in ("warn", "fail"):
                worst = f"{worst_check['metric']}={worst_check['value']:.4f} ({worst_check['reason']})"
            base_str = ""
            if args.baseline:
                bv = v.get("baseline_verdict") or {}
                bstatus = bv.get("status", "-")
                bicon = _BASE_ICON.get(bstatus, "?")
                blabel = f"{bicon} {bstatus}"
                if tty:
                    blabel = f"{_COLOR.get(bstatus, '')}{blabel}{_RESET}"
                bworst = bv.get("worst") or {}
                bworst_str = ""
                if bworst and bworst.get("status") in ("regress", "warn"):
                    dv = bworst.get("delta")
                    dv_str = f"{dv:+.4g}" if isinstance(dv, (int, float)) else "?"
                    bworst_str = f"{bworst.get('metric')} Δ{dv_str}"
                base_str = f"   {blabel:<18} {bworst_str}"
            print(f"{v['scene']:<28} {_fmt_status(v['status'], tty):<20} "
                  f"{v['n_pass']:>3}  {v['n_warn']:>3}  {v['n_fail']:>3}  "
                  f"{v['n_skip']:>3}  {v['n_missing']:>3}   {worst}{base_str}")
        # summary
        n_fail = sum(1 for v in scenes if v["status"] == "fail")
        n_warn = sum(1 for v in scenes if v["status"] == "warn")
        n_pass = sum(1 for v in scenes if v["status"] == "pass")
        n_skip = sum(1 for v in scenes if v["status"] == "skip")
        print("-" * (90 + (30 if args.baseline else 0)))
        summary = f"{len(scenes)} scenes: pass={n_pass} warn={n_warn} fail={n_fail} skip={n_skip}"
        if args.baseline:
            b_regress = sum(1 for v in scenes
                            if (v.get("baseline_verdict") or {}).get("status") == "regress")
            b_warn = sum(1 for v in scenes
                         if (v.get("baseline_verdict") or {}).get("status") == "warn")
            b_ok = sum(1 for v in scenes
                       if (v.get("baseline_verdict") or {}).get("status") == "ok")
            summary += f"  |  baseline: ok={b_ok} warn={b_warn} regress={b_regress}"
        print(summary)

    n_fail = sum(1 for v in scenes if v["status"] == "fail")
    n_warn = sum(1 for v in scenes if v["status"] == "warn")
    n_regress = sum(1 for v in scenes
                    if (v.get("baseline_verdict") or {}).get("status") == "regress") \
        if args.baseline else 0
    n_bwarn = sum(1 for v in scenes
                  if (v.get("baseline_verdict") or {}).get("status") == "warn") \
        if args.baseline else 0
    if n_fail or n_regress:
        return 1
    if args.strict and (n_warn or n_bwarn):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
