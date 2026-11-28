"""health_report.py —— 出一份可分享的 StyleMorphWorld 健康报告。

Build27 加。前几次 Build 把 gate ✓/⚠/✗、baseline Δ、sparkline 全铺到 gallery
上,但 gallery 是本地 HTML —— PR 评论 / status page / Slack snippet 里没法直接
挂。这里把已有汇总(`core.health_summary`)拼一份 markdown(默认)或 JSON:

- header + `## Overall`:一行 gate rollup + baseline rollup
- `## Gate` / `## Baseline`:每桶 status → count 表
- `## Worst`:两张排序表(gate + baseline), Build27 的按幅度排序直接生效
- `## Trend`:每条 sparkline metric 一行 `scene · metric · ▁▃▆█ · first→last`
  (需归档 ≥2 份 baseline_history)
- `## Snapshots`:归档时间线,复用 `summarize_history`

生成的 md 直接贴 PR/Slack 就能看。JSON 版给 CI 消费。

用法:

    # 从当前 outputs/ + gallery/manifest.json 出 md 到 stdout
    python scripts/health_report.py

    # 落盘 + JSON
    python scripts/health_report.py --out outputs/gallery/health.md
    python scripts/health_report.py --json --out outputs/gallery/health.json

    # 只挑几条 sparkline metric
    python scripts/health_report.py --sparkline-metric morph_summary.centroid_drift_mean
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

from core.baseline_history import (  # noqa: E402
    list_scenes as history_list_scenes,
    load_history,
    metric_trend,
)
from core.gallery_sparkline import SPARKLINE_METRICS  # noqa: E402
from core.health_summary import (  # noqa: E402
    overall_baseline_status,
    overall_gate_status,
    summarize_history,
    summarize_manifest,
)


# unicode sparkline bars — same 8-step ramp as scripts/baseline_trend.py so
# `--sparkline` output there matches this report visually.
_SPARK_BARS = "▁▂▃▄▅▆▇█"

# One-word rollup → emoji + label used in `## Overall`. Kept ascii-only so the
# report renders identically in Slack / GitHub / plain terminals.
_GATE_LABEL = {
    "pass": ("✓", "pass"),
    "warn": ("⚠", "warn"),
    "fail": ("✗", "fail"),
    "skip": ("·", "skip"),
}
_BASE_LABEL = {
    "ok": ("✓", "ok"),
    "warn": ("⚠", "warn"),
    "regress": ("↑↑", "regress"),
    "improve": ("↓", "improve"),
    "skip": ("·", "skip"),
}


def _ascii_sparkline(values: list) -> str:
    """Same semantics as baseline_trend._ascii_sparkline (Build26)."""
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


def _fmt_num(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, float)):
        return f"{v:.4g}"
    return str(v)


def _load_manifest(gallery_dir: Path) -> Optional[dict]:
    p = gallery_dir / "manifest.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _resolve_summary(manifest: Optional[dict]) -> dict:
    """Prefer manifest["summary"] (fresh from build_gallery), else recompute."""
    if manifest and isinstance(manifest.get("summary"), dict):
        return manifest["summary"]
    scenes = (manifest or {}).get("scenes") or []
    return summarize_manifest(scenes)


def _trend_rows(history, scenes: list[str],
                metrics: list[str]) -> list[dict]:
    """One row per (scene, metric) — filtered to metrics in `metrics`.

    Rows without at least one real datapoint are dropped so the report only
    lists trends the user can actually eyeball.
    """
    out: list[dict] = []
    if not history:
        return out
    for scene in scenes:
        for metric in metrics:
            rows = metric_trend(history, scene, metric)
            vals = [r["value"] for r in rows]
            real = [v for v in vals if v is not None]
            if not real:
                continue
            spark = _ascii_sparkline(vals)
            first = next((v for v in vals if v is not None), None)
            last = next((v for v in reversed(vals) if v is not None), None)
            out.append({
                "scene": scene,
                "metric": metric,
                "sparkline": spark,
                "first": first,
                "last": last,
                "n_points": len(real),
            })
    return out


# ---------------------------------------------------------------------------
# markdown render
# ---------------------------------------------------------------------------


def _md_header(title: str, sub: Optional[str]) -> list[str]:
    lines = [f"# {title}"]
    if sub:
        lines.append("")
        lines.append(f"_{sub}_")
    return lines


def _md_overall(summary: dict) -> list[str]:
    g = overall_gate_status(summary)
    b = overall_baseline_status(summary)
    gs, gl = _GATE_LABEL.get(g, ("?", g))
    bs, bl = _BASE_LABEL.get(b, ("?", b))
    n = summary.get("n_scenes", 0)
    return [
        "",
        "## Overall",
        "",
        f"- **Gate**: {gs} {gl} ({n} scenes)",
        f"- **Baseline**: {bs} {bl}",
    ]


def _md_counts_table(header: str, keys: list[str], counts: dict) -> list[str]:
    """Compact `| status | N |` table; skips keys with count 0 except header set."""
    lines = ["", f"## {header}", "", "| status | count |", "|---|---:|"]
    for k in keys:
        c = counts.get(k, 0)
        if c or k in {"pass", "ok"}:
            lines.append(f"| {k} | {c} |")
    return lines


def _md_worst(summary: dict) -> list[str]:
    lines = ["", "## Worst"]
    gw = summary.get("gate_worst") or []
    if gw:
        lines += [
            "",
            "### Gate (fail > warn, then |value|)",
            "",
            "| scene | status | metric | value | reason |",
            "|---|---|---|---:|---|",
        ]
        for w in gw:
            lines.append(
                f"| `{w.get('name')}` | {w.get('status')} | "
                f"`{w.get('metric') or '-'}` | {_fmt_num(w.get('value'))} | "
                f"{w.get('reason') or ''} |"
            )
    bw = summary.get("baseline_worst") or []
    if bw:
        lines += [
            "",
            "### Baseline (regress > warn, then |rel_delta|)",
            "",
            "| scene | status | metric | baseline | current | delta | rel |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
        for w in bw:
            rel = w.get("rel_delta")
            rel_s = f"{rel * 100:+.1f}%" if isinstance(rel, (int, float)) else "-"
            lines.append(
                f"| `{w.get('name')}` | {w.get('status')} | "
                f"`{w.get('metric') or '-'}` | {_fmt_num(w.get('baseline'))} | "
                f"{_fmt_num(w.get('current'))} | {_fmt_num(w.get('delta'))} | "
                f"{rel_s} |"
            )
    if not gw and not bw:
        lines += ["", "_no scenes above warn/regress — everything green._"]
    return lines


def _md_trend(trend_rows: list[dict]) -> list[str]:
    if not trend_rows:
        return ["", "## Trend", "", "_baseline_history/ has <2 snapshots — sparkline skipped._"]
    lines = [
        "", "## Trend", "",
        "| scene | metric | trend | first | last | n |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in trend_rows:
        lines.append(
            f"| `{r['scene']}` | `{r['metric']}` | `{r['sparkline'] or '-'}` | "
            f"{_fmt_num(r['first'])} | {_fmt_num(r['last'])} | {r['n_points']} |"
        )
    return lines


def _md_snapshots(hist_rows: list[dict]) -> list[str]:
    if not hist_rows:
        return []
    lines = [
        "", "## Snapshots", "",
        "| build | timestamp | scenes | metrics | pass | skip |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in hist_rows:
        tag = r["build_tag"] + (" ★" if r["is_current"] else "")
        lines.append(
            f"| `{tag}` | {r['iso']} | {r['n_scenes']} | {r['n_metrics']} "
            f"| {r['n_scenes_pass']} | {r['n_scenes_skip']} |"
        )
    return lines


def render_markdown(summary: dict, trend_rows: list[dict],
                    hist_rows: list[dict], *, title: str,
                    sub: Optional[str],
                    include_history: bool = True) -> str:
    lines: list[str] = []
    lines += _md_header(title, sub)
    lines += _md_overall(summary)
    lines += _md_counts_table(
        "Gate", ["pass", "warn", "fail", "skip", "missing", "unknown"],
        summary.get("gate") or {},
    )
    lines += _md_counts_table(
        "Baseline",
        ["ok", "warn", "regress", "improve",
         "missing_baseline", "missing_current", "skip", "unknown"],
        summary.get("baseline") or {},
    )
    lines += _md_worst(summary)
    # Skip both history sections when the caller opted out (--no-history) —
    # printing the "<2 snapshots" stub there would confuse "history unavailable"
    # with "history had no metrics".
    if include_history:
        lines += _md_trend(trend_rows)
        lines += _md_snapshots(hist_rows)
    return "\n".join(lines).rstrip() + "\n"


def render_json(summary: dict, trend_rows: list[dict],
                hist_rows: list[dict], *, title: str,
                sub: Optional[str],
                include_history: bool = True) -> str:
    payload = {
        "title": title,
        "sub": sub,
        "overall": {
            "gate": overall_gate_status(summary),
            "baseline": overall_baseline_status(summary),
        },
        "summary": summary,
    }
    if include_history:
        payload["trend"] = trend_rows
        payload["snapshots"] = hist_rows
    return json.dumps(payload, indent=2) + "\n"


# ---------------------------------------------------------------------------
# CLI glue
# ---------------------------------------------------------------------------


def build_report(*,
                 gallery_dir: Path,
                 history_dir: Path,
                 baseline_path: Optional[Path],
                 include_history: bool,
                 sparkline_metrics: Optional[list[str]],
                 title: str,
                 sub: Optional[str]) -> tuple[dict, list[dict], list[dict]]:
    """Return (summary, trend_rows, hist_rows) — shared by md/json renderers."""
    manifest = _load_manifest(gallery_dir)
    summary = _resolve_summary(manifest)

    hist_rows: list[dict] = []
    trend_rows: list[dict] = []
    if include_history:
        history = load_history(
            history_dir,
            None if baseline_path is None else str(baseline_path),
        )
        hist_rows = summarize_history(history)
        # scene set: prefer manifest cards (matches gallery), fall back to
        # every scene seen across history so a report can still show trends
        # for scenes that are not currently on disk.
        scenes = [c["name"] for c in (manifest or {}).get("scenes", [])]
        if not scenes:
            scenes = history_list_scenes(history)
        if sparkline_metrics is None:
            metrics = [entry["metric"] for entry in SPARKLINE_METRICS]
        else:
            metrics = list(sparkline_metrics)
        trend_rows = _trend_rows(history, scenes, metrics)

    return summary, trend_rows, hist_rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gallery-dir",
                   default=str(_REPO_ROOT / "outputs" / "gallery"),
                   help="dir with manifest.json (build_gallery.py output)")
    p.add_argument("--history-dir",
                   default=str(_REPO_ROOT / "configs" / "baseline_history"),
                   help="dir of archived baseline snapshots")
    p.add_argument("--baseline-path",
                   default=str(_REPO_ROOT / "configs" / "quality_baselines.json"),
                   help="current baseline to append at the tail of history")
    p.add_argument("--no-history", action="store_true",
                   help="omit the Trend + Snapshots sections")
    p.add_argument("--sparkline-metric", action="append", default=None,
                   metavar="METRIC",
                   help="metric to include in the Trend table; repeat to add "
                        "more. Defaults to core.gallery_sparkline.SPARKLINE_METRICS.")
    p.add_argument("--title", default="StyleMorphWorld · health report")
    p.add_argument("--sub", default=None,
                   help="optional sub-title / caption line under the title")
    p.add_argument("--out", default=None,
                   help="write to this path instead of stdout")
    p.add_argument("--json", action="store_true",
                   help="emit JSON instead of markdown")
    args = p.parse_args()

    gallery_dir = Path(args.gallery_dir).resolve()
    history_dir = Path(args.history_dir).resolve()
    baseline_path = Path(args.baseline_path).resolve() if args.baseline_path else None

    summary, trend_rows, hist_rows = build_report(
        gallery_dir=gallery_dir,
        history_dir=history_dir,
        baseline_path=baseline_path,
        include_history=not args.no_history,
        sparkline_metrics=args.sparkline_metric,
        title=args.title,
        sub=args.sub,
    )

    if args.json:
        text = render_json(summary, trend_rows, hist_rows,
                           title=args.title, sub=args.sub,
                           include_history=not args.no_history)
    else:
        text = render_markdown(summary, trend_rows, hist_rows,
                               title=args.title, sub=args.sub,
                               include_history=not args.no_history)

    if args.out:
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
        print(f"[health-report] wrote {out_p}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
