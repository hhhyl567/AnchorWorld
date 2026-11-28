"""baseline_trend.py —— 打印某个 scene / metric 在归档快照上的历史轨迹。

Build24 加。前提是用了 `update_baseline.py --archive`(或手工放到
`configs/baseline_history/`),否则只显示"当前"这一列。

用法:
    # 列出所有 scene(供 --scene 参数选)
    python scripts/baseline_trend.py --list-scenes

    # 某个 scene 所有 metric 的轨迹
    python scripts/baseline_trend.py --scene 3x3_images

    # 单条 metric,完整历史
    python scripts/baseline_trend.py --scene 3x3_images \\
        --metric morph_summary.centroid_drift_mean

    # 机器可读
    python scripts/baseline_trend.py --scene 3x3_images --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.baseline_history import (  # noqa: E402
    list_metrics,
    list_scenes,
    load_history,
    metric_trend,
)
from core.health_summary import summarize_history  # noqa: E402


_ARROW_UP = "↑"
_ARROW_DOWN = "↓"
_ARROW_FLAT = "·"

# Build26: unicode block bars for `--sparkline`. Same 8-step ramp used by tools
# like git-graph / spark(1). Rendered inline next to metric_trend rows so CLI
# users get the same at-a-glance signal the gallery card shows.
_SPARK_BARS = "▁▂▃▄▅▆▇█"


def _ascii_sparkline(values: list[float]) -> str:
    """Return an 8-step block sparkline for a value sequence.

    Empty / all-None / <2 real points → empty string (matches SVG semantics).
    None values become a space so the bar keeps its slot without misleading.
    Flat sequences render as the lowest bar (▁) rather than a mid bar — makes
    "stable" and "empty" visually distinct.
    """
    real = [v for v in values if v is not None]
    if len(real) < 2:
        return ""
    lo, hi = min(real), max(real)
    span = hi - lo
    out = []
    for v in values:
        if v is None:
            out.append(" ")
            continue
        if span <= 1e-12:
            out.append(_SPARK_BARS[0])
        else:
            idx = int(round((v - lo) / span * (len(_SPARK_BARS) - 1)))
            idx = max(0, min(len(_SPARK_BARS) - 1, idx))
            out.append(_SPARK_BARS[idx])
    return "".join(out)


def _fmt_value(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        # keep the same precision as eval_report snapshots (~4 sig figs)
        return f"{v:.4g}"
    return str(v)


def _fmt_delta(delta, delta_pct) -> str:
    if delta is None:
        return ""
    arrow = _ARROW_UP if delta > 0 else (_ARROW_DOWN if delta < 0 else _ARROW_FLAT)
    pct = f" ({delta_pct * 100:+.1f}%)" if delta_pct is not None else ""
    return f" {arrow}{delta:+.4g}{pct}"


def _print_metric_trend(scene: str, metric: str, rows: list[dict],
                        tty: bool, spark: bool = False) -> None:
    print(f"scene={scene}  metric={metric}")
    if spark:
        vals = [r["value"] for r in rows]
        bars = _ascii_sparkline(vals)
        if bars:
            first = next((r for r in rows if r["value"] is not None), None)
            last = next((r for r in reversed(rows) if r["value"] is not None), None)
            print(f"trend: {bars}   "
                  f"({_fmt_value(first['value']) if first else '-'} → "
                  f"{_fmt_value(last['value']) if last else '-'})")
    print(f"{'build':<14} {'timestamp':<20} {'value':<14} delta")
    print("-" * 70)
    for r in rows:
        tag = r["build_tag"] + (" *" if r["is_current"] else "")
        val = _fmt_value(r["value"])
        delta = _fmt_delta(r["delta_from_prev"], r["delta_pct"])
        print(f"{tag:<14} {r['iso']:<20} {val:<14}{delta}")


def _print_scene_trend(scene: str, metrics: list[str],
                       history, tty: bool, spark: bool = False) -> None:
    """Compact multi-metric view: rows = metric, cols = snapshot."""
    if not history:
        print("(no history)")
        return
    header = [f"{'metric':<44}"]
    for snap in history:
        marker = "*" if snap.is_current else " "
        header.append(f"{snap.build_tag[:10]}{marker:<1}")
    if spark:
        header.append("trend")
    print("  ".join(header))
    print("-" * (44 + 12 * len(history) + (10 if spark else 0)))
    for metric in metrics:
        rows = metric_trend(history, scene, metric)
        cells = [f"{metric:<44}"]
        for r in rows:
            cells.append(f"{_fmt_value(r['value']):<11}")
        if spark:
            bars = _ascii_sparkline([r["value"] for r in rows])
            cells.append(bars or "-")
        print("  ".join(cells))


def _print_history_summary(history, as_json: bool = False) -> None:
    """--summary: one row per snapshot with n_scenes/n_metrics/gate counts.

    Answers "which builds are we comparing?" without dumping every metric.
    """
    rows = summarize_history(history)
    if as_json:
        json.dump({"snapshots": rows}, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return
    if not rows:
        print("(no snapshots)")
        return
    print(f"{'build':<14} {'timestamp':<20} {'scenes':>7} {'metrics':>8}"
          f" {'pass':>5} {'skip':>5}  path")
    print("-" * 96)
    for r in rows:
        tag = r["build_tag"] + (" *" if r["is_current"] else "")
        print(f"{tag:<14} {r['iso']:<20} {r['n_scenes']:>7} "
              f"{r['n_metrics']:>8} {r['n_scenes_pass']:>5} "
              f"{r['n_scenes_skip']:>5}  {r['path']}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--history-dir",
                   default=str(_REPO_ROOT / "configs" / "baseline_history"),
                   help="dir of archived baseline snapshots "
                        "(update_baseline.py --archive writes here)")
    p.add_argument("--current",
                   default=str(_REPO_ROOT / "configs" / "quality_baselines.json"),
                   help="current baseline file to append at the end")
    p.add_argument("--no-current", action="store_true",
                   help="don't include the current baseline (history only)")
    p.add_argument("--scene", default=None,
                   help="scene to plot (required unless --list-scenes)")
    p.add_argument("--metric", default=None,
                   help="single metric to plot; omit to see all metrics for the scene")
    p.add_argument("--list-scenes", action="store_true",
                   help="print scenes seen across history and exit")
    p.add_argument("--list-metrics", action="store_true",
                   help="print metrics seen across history (or in --scene) and exit")
    p.add_argument("--json", action="store_true",
                   help="machine-readable JSON output")
    # Build26
    p.add_argument("--sparkline", action="store_true",
                   help="prepend a unicode block sparkline to each metric row"
                        " (empty for <2 data points)")
    p.add_argument("--summary", action="store_true",
                   help="print one row per snapshot with scene/metric counters"
                        " (ignores --scene/--metric)")
    args = p.parse_args()

    current = None if args.no_current else args.current
    history = load_history(args.history_dir, current)

    if args.summary:
        _print_history_summary(history, as_json=args.json)
        return 0

    if args.list_scenes:
        scenes = list_scenes(history)
        if args.json:
            json.dump({"scenes": scenes}, sys.stdout, indent=2)
            sys.stdout.write("\n")
        else:
            for s in scenes:
                print(s)
        return 0

    if args.list_metrics:
        metrics = list_metrics(history, scene=args.scene)
        if args.json:
            json.dump({"scene": args.scene, "metrics": metrics},
                      sys.stdout, indent=2)
            sys.stdout.write("\n")
        else:
            for m in metrics:
                print(m)
        return 0

    if not history:
        print("[baseline-trend] no snapshots found "
              f"(history_dir={args.history_dir}, current={current})",
              file=sys.stderr)
        return 2

    if args.scene is None:
        print("[baseline-trend] --scene is required "
              "(use --list-scenes to see options)", file=sys.stderr)
        return 2

    tty = sys.stdout.isatty()

    if args.metric is not None:
        rows = metric_trend(history, args.scene, args.metric)
        if args.json:
            payload = {"scene": args.scene, "metric": args.metric,
                       "history": rows}
            if args.sparkline:
                payload["sparkline"] = _ascii_sparkline(
                    [r["value"] for r in rows])
            json.dump(payload, sys.stdout, indent=2)
            sys.stdout.write("\n")
        else:
            _print_metric_trend(args.scene, args.metric, rows, tty,
                                spark=args.sparkline)
        return 0

    # all metrics for the scene
    metrics = list_metrics(history, scene=args.scene)
    if args.json:
        data = {
            "scene": args.scene,
            "snapshots": [s.to_summary() for s in history],
            "metrics": {m: metric_trend(history, args.scene, m) for m in metrics},
        }
        if args.sparkline:
            data["sparklines"] = {
                m: _ascii_sparkline(
                    [r["value"] for r in metric_trend(history, args.scene, m)])
                for m in metrics
            }
        json.dump(data, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        _print_scene_trend(args.scene, metrics, history, tty,
                           spark=args.sparkline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
