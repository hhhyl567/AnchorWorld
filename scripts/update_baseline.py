"""update_baseline.py —— 扫 outputs/,把当前 eval_report.json 的关键 metric
快照到 configs/quality_baselines.json。

Build21 加。用法:
    # 预览要写什么(不动盘)
    python scripts/update_baseline.py --dry-run

    # 写入(默认输出到 configs/quality_baselines.json)
    python scripts/update_baseline.py --build Build21

    # 只更新单个场景
    python scripts/update_baseline.py --scene 3x3_images

    # 覆盖前把旧 baseline 归档到 configs/baseline_history/(Build24 起)
    python scripts/update_baseline.py --build Build24 --archive

行为:
- 扫 `outputs/*/eval_report.json`
- 保留旧 baseline 里已有的 scenes 未提到的键(单场景更新时其它场景不动)
- 每个场景收集 METRIC_KEYS 里的 metric,存点号路径 + 类型稳定的字面量
- 未跑到的 metric 静默略过(不写 null,保持 diff 干净)
- gate_status 从 report.gate_verdict.status 拿(缺则不写)

`--dry-run` 只 print 出 diff(新增/变化的 metric),不覆盖文件。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.quality_gates import _get_dotted, load_gate_config  # noqa: E402


# baseline 里存哪些字段。dotted key 与 quality_gates.json / _get_dotted 对齐。
# 顶层 total_points / grid 单独处理(不是 dotted)。
METRIC_KEYS: list[str] = [
    "morph_summary.centroid_drift_mean",
    "morph_summary.centroid_drift_max",
    "morph_summary.pointcount_ratio_min",
    "morph_summary.pointcount_ratio_mean",
    "morph_summary.num_morph_tiles",
    "seam_signals.seam_delta_median",
    "seam_signals.num_seam_points",
]


def _extract_scene_snapshot(report: dict) -> dict[str, Any]:
    """从一份 eval_report.json dict 里挑出 baseline 关心的字段。"""
    snap: dict[str, Any] = {}
    tot = report.get("total_points")
    if isinstance(tot, (int, float)):
        snap["total_points"] = int(tot) if float(tot).is_integer() else float(tot)
    for key in METRIC_KEYS:
        v = _get_dotted(report, key)
        if v is None:
            continue
        # `num_*` 保留整数
        if key.endswith(("num_morph_tiles", "num_seam_points")):
            snap[key] = int(v)
        else:
            snap[key] = float(v)
    grid = report.get("grid")
    if isinstance(grid, list) and len(grid) == 2:
        snap["grid"] = [int(grid[0]), int(grid[1])]
    gate = report.get("gate_verdict") or {}
    status = gate.get("status")
    if status:
        snap["gate_status"] = status
    return snap


def _scan_outputs(outputs: Path, filter_scenes: Optional[set[str]]) -> dict[str, dict]:
    """扫每个场景;返回 {scene_name: snapshot_dict}。"""
    scenes: dict[str, dict] = {}
    if not outputs.exists():
        return scenes
    for scene_dir in sorted(outputs.iterdir()):
        if not scene_dir.is_dir():
            continue
        if filter_scenes and scene_dir.name not in filter_scenes:
            continue
        report_path = scene_dir / "eval_report.json"
        if not report_path.exists():
            continue
        try:
            with report_path.open() as f:
                report = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"[baseline] warn: could not read {report_path}: {e}",
                  file=sys.stderr)
            continue
        scenes[scene_dir.name] = _extract_scene_snapshot(report)
    return scenes


def _diff_scenes(old: dict, new: dict) -> list[str]:
    """老 baseline vs 新 baseline 的 human-readable diff。"""
    lines: list[str] = []
    old_scenes = old.get("scenes", {}) if isinstance(old, dict) else {}
    for name in sorted(set(list(old_scenes.keys()) + list(new.keys()))):
        o = old_scenes.get(name)
        n = new.get(name)
        if o is None:
            lines.append(f"  + {name}: NEW ({len(n or {})} keys)")
            continue
        if n is None:
            lines.append(f"  - {name}: REMOVED (was in old baseline)")
            continue
        # per-key diff
        keys = sorted(set(list(o.keys()) + list(n.keys())))
        row = []
        for k in keys:
            ov = o.get(k)
            nv = n.get(k)
            if ov == nv:
                continue
            if isinstance(ov, (int, float)) and isinstance(nv, (int, float)):
                d = nv - ov
                row.append(f"{k}: {ov} → {nv} (Δ{d:+.4g})")
            else:
                row.append(f"{k}: {ov!r} → {nv!r}")
        if row:
            lines.append(f"  ~ {name}: {'; '.join(row)}")
    if not lines:
        lines.append("  (no changes)")
    return lines


def _archive_current(out_p: Path, archive_dir: Path,
                     old_baseline: dict) -> Optional[Path]:
    """把即将被覆盖的旧 baseline 复制到 archive_dir。

    命名 `<snapshot_build>-<YYYYMMDDTHHMMSS>.json`,时间戳取被归档文件的 mtime
    (与 `core.baseline_history._parse_archive_name` 对齐)。同秒重名时追加
    `_<seq>` 后缀,不覆盖已有归档。返回写出的归档路径;若源文件不存在则返回
    None(首次跑没有可归档的旧文件)。
    """
    if not out_p.exists():
        return None
    archive_dir.mkdir(parents=True, exist_ok=True)
    src_stat = out_p.stat()
    ts = datetime.fromtimestamp(src_stat.st_mtime).strftime("%Y%m%dT%H%M%S")
    build_tag = (old_baseline.get("snapshot_build")
                 or out_p.stem or "baseline").strip() or "baseline"
    # sanitise: no path separators / spaces in filenames
    safe_tag = build_tag.replace("/", "_").replace(" ", "_")
    base_name = f"{safe_tag}-{ts}"
    target = archive_dir / f"{base_name}.json"
    seq = 2
    while target.exists():
        target = archive_dir / f"{base_name}_{seq}.json"
        seq += 1
    shutil.copy2(out_p, target)
    return target


def update_baseline(outputs_dir: str,
                    out_path: str,
                    build_tag: str,
                    scenes_filter: Optional[list[str]] = None,
                    dry_run: bool = False,
                    archive: bool = False,
                    archive_dir: Optional[str] = None) -> dict:
    """核心入口。返回新 baseline dict(即使 dry_run)。

    `archive=True` 时,在写新文件之前把当前 `out_path` 复制到 `archive_dir`
    (默认 `<out_path>.parent / baseline_history`)。dry-run 下不真归档,
    但会打印将会归档到哪。
    """
    outputs = Path(outputs_dir).resolve()
    out_p = Path(out_path).resolve()
    filter_set = set(scenes_filter) if scenes_filter else None

    new_scenes = _scan_outputs(outputs, filter_set)

    # 读旧 baseline,单场景过滤时保留其它场景不动
    old_baseline: dict = {"scenes": {}}
    if out_p.exists():
        try:
            with out_p.open() as f:
                old_baseline = json.load(f)
        except (json.JSONDecodeError, OSError):
            pass

    if filter_set:
        merged_scenes = dict(old_baseline.get("scenes") or {})
        merged_scenes.update(new_scenes)
        final_scenes = merged_scenes
    else:
        final_scenes = new_scenes

    baseline = {
        "_doc": (f"{build_tag} snapshot of eval_report metrics for every scene. "
                 "Regression checker (scripts/check_quality_gates.py --baseline) "
                 "diffs future runs against these; gates in "
                 "configs/quality_gates.json remain the absolute pass/fail."),
        "snapshot_build": build_tag,
        "scenes": final_scenes,
    }

    diff_lines = _diff_scenes(old_baseline, final_scenes)
    print(f"[baseline] source: {outputs}")
    print(f"[baseline] target: {out_p}")
    print(f"[baseline] snapshot_build: {build_tag}")
    print(f"[baseline] scenes: {len(final_scenes)} "
          f"(filtered: {sorted(filter_set) if filter_set else 'all'})")
    print("[baseline] diff:")
    for line in diff_lines:
        print(line)

    if dry_run:
        if archive and out_p.exists():
            adir = Path(archive_dir).resolve() if archive_dir else (
                out_p.parent / "baseline_history")
            print(f"[baseline] archive (dry-run) → {adir}/")
        print("[baseline] dry-run — no file written")
        return baseline

    if archive:
        adir = Path(archive_dir).resolve() if archive_dir else (
            out_p.parent / "baseline_history")
        archived = _archive_current(out_p, adir, old_baseline)
        if archived is not None:
            print(f"[baseline] archived previous → {archived}")
        else:
            print("[baseline] archive requested but no existing file to archive")

    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w") as f:
        json.dump(baseline, f, indent=2)
        f.write("\n")
    print(f"[baseline] wrote {out_p}")
    return baseline


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--outputs", default=str(_REPO_ROOT / "outputs"))
    p.add_argument("--out", default=str(_REPO_ROOT / "configs" / "quality_baselines.json"))
    p.add_argument("--build", default="Build21",
                   help="tag written to snapshot_build")
    p.add_argument("--scene", action="append", default=None,
                   help="only update this scene (repeatable); others left as-is in the file")
    p.add_argument("--dry-run", action="store_true",
                   help="show diff but don't overwrite the baseline file")
    p.add_argument("--archive", action="store_true",
                   help="before overwriting, copy the existing baseline into "
                        "configs/baseline_history/<snapshot_build>-<ts>.json "
                        "(Build24). Enables scripts/baseline_trend.py to plot "
                        "per-metric history across snapshots.")
    p.add_argument("--archive-dir", default=None,
                   help="override archive directory (default: sibling "
                        "'baseline_history' next to --out).")
    args = p.parse_args()

    update_baseline(args.outputs, args.out, args.build,
                    scenes_filter=args.scene, dry_run=args.dry_run,
                    archive=args.archive, archive_dir=args.archive_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
