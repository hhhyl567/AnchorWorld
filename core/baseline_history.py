"""baseline_history —— 读取 configs/baseline_history/ 里的旧 baseline 快照,
按时间排序,方便追踪某个 scene/metric 的历史轨迹。

Build24 起用。补 [[quality_baselines]] 的短板:`update_baseline.py` 每次
写 `configs/quality_baselines.json` 都直接覆盖上一份,回归检测能挡当前一步
的漂移,但看不到"从 Build21 首次快照到今天"的整段趋势。

约定:
- 归档目录默认 `configs/baseline_history/`。
- 归档文件名 `<snapshot_build>-<YYYYMMDDTHHMMSS>.json`;必要时追加
  `_<counter>` 防止同秒重名。timestamp 直接来自被归档文件的 mtime。
- 归档内容就是原始 `quality_baselines.json` 的整份 JSON(不精简)。
- `load_history()` 读归档 + 可选的"当前" baseline,一起排序返回,让
  `baseline_trend.py` 只用一个视图就打得出完整轨迹。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Union


# 归档文件名格式,与 update_baseline.py::archive_current 对齐。
# 例:`Build21-20260712T093015.json` 或 `Build21-20260712T093015_2.json`。
_ARCHIVE_RE = re.compile(
    r"^(?P<build>.+?)-(?P<ts>\d{8}T\d{6})(?:_(?P<seq>\d+))?\.json$"
)


@dataclass
class HistorySnapshot:
    """一份历史 baseline 快照。"""

    path: Path
    build_tag: str
    timestamp: float           # POSIX seconds; 用作排序 key
    is_current: bool = False   # True 表示这是当前 quality_baselines.json,不是归档
    scenes: dict = field(default_factory=dict)

    @property
    def iso(self) -> str:
        """timestamp 的可读 ISO(秒精度)。"""
        return datetime.fromtimestamp(self.timestamp).strftime("%Y-%m-%dT%H:%M:%S")

    def to_summary(self) -> dict:
        return {
            "path": str(self.path),
            "build_tag": self.build_tag,
            "timestamp": self.timestamp,
            "iso": self.iso,
            "is_current": self.is_current,
            "n_scenes": len(self.scenes),
        }


def _parse_archive_name(name: str) -> Optional[tuple[str, float]]:
    """`Build21-20260712T093015.json` → (build_tag, POSIX seconds)。

    失败(不匹配格式或时间戳无法 parse)返回 None,调用侧会回退到 stat mtime。
    """
    m = _ARCHIVE_RE.match(name)
    if not m:
        return None
    try:
        dt = datetime.strptime(m.group("ts"), "%Y%m%dT%H%M%S")
    except ValueError:
        return None
    return m.group("build"), dt.timestamp()


def _read_baseline(path: Path) -> dict:
    """安全读一份 baseline JSON;损坏文件返回空 scenes(不炸)。"""
    try:
        with path.open() as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {"scenes": {}}


def load_history(history_dir: Union[str, Path],
                 current_path: Optional[Union[str, Path]] = None
                 ) -> list[HistorySnapshot]:
    """读归档目录 + 可选的"当前" baseline,按 timestamp 升序返回。

    - `history_dir` 不存在或为空 → 只返回 current(如果给了 current_path 且文件在)。
    - `current_path` 缺失/不存在 → 只返回归档。
    - 若某归档文件名不符合格式,`build_tag` 回落到不带 `.json` 的文件名,
      `timestamp` 回落到 stat mtime。这样即使有人手动放了老快照进来也能被
      trend CLI 显示,而不是被静默丢掉。
    """
    hdir = Path(history_dir)
    snapshots: list[HistorySnapshot] = []

    if hdir.exists() and hdir.is_dir():
        for p in sorted(hdir.iterdir()):
            if not p.is_file() or p.suffix != ".json":
                continue
            parsed = _parse_archive_name(p.name)
            if parsed is not None:
                build_tag, ts = parsed
            else:
                build_tag = p.stem
                ts = p.stat().st_mtime
            data = _read_baseline(p)
            snapshots.append(HistorySnapshot(
                path=p,
                build_tag=data.get("snapshot_build") or build_tag,
                timestamp=ts,
                is_current=False,
                scenes=data.get("scenes") or {},
            ))

    if current_path is not None:
        cp = Path(current_path)
        if cp.exists():
            data = _read_baseline(cp)
            snapshots.append(HistorySnapshot(
                path=cp,
                build_tag=data.get("snapshot_build") or cp.stem,
                timestamp=cp.stat().st_mtime,
                is_current=True,
                scenes=data.get("scenes") or {},
            ))

    snapshots.sort(key=lambda s: (s.timestamp, 0 if s.is_current else -1, s.path.name))
    return snapshots


def metric_trend(history: list[HistorySnapshot],
                 scene: str,
                 metric: str) -> list[dict]:
    """从多份 snapshot 里抽某 scene 某 metric 的轨迹。

    返回按时间升序的列表,每项 ``{build_tag, timestamp, iso, value, is_current,
    delta_from_prev, delta_pct}``。metric 值只在真实数值出现的快照上收录;
    metric 缺失的快照会带 `value=None`(便于 CLI 看出"这次没跑到")。
    """
    rows: list[dict] = []
    prev_val: Optional[float] = None
    for snap in history:
        scene_dict = snap.scenes.get(scene) or {}
        val = scene_dict.get(metric)
        try:
            fval = float(val) if val is not None else None
        except (TypeError, ValueError):
            fval = None
        delta = None
        delta_pct = None
        if fval is not None and prev_val is not None:
            delta = fval - prev_val
            if abs(prev_val) > 1e-9:
                delta_pct = delta / abs(prev_val)
        rows.append({
            "build_tag": snap.build_tag,
            "timestamp": snap.timestamp,
            "iso": snap.iso,
            "value": fval,
            "is_current": snap.is_current,
            "delta_from_prev": delta,
            "delta_pct": delta_pct,
        })
        if fval is not None:
            prev_val = fval
    return rows


def list_scenes(history: list[HistorySnapshot]) -> list[str]:
    """所有历史里出现过的 scene 名(去重,字典序)。"""
    names: set[str] = set()
    for snap in history:
        names.update(snap.scenes.keys())
    return sorted(names)


def list_metrics(history: list[HistorySnapshot],
                 scene: Optional[str] = None) -> list[str]:
    """所有历史里出现过的 metric 名(去重,字典序)。

    传 `scene` 只列该场景下的 metric;否则跨场景取并集。
    """
    names: set[str] = set()
    for snap in history:
        scene_iter = ([snap.scenes.get(scene)]
                      if scene is not None else snap.scenes.values())
        for scene_dict in scene_iter:
            if not isinstance(scene_dict, dict):
                continue
            for k, v in scene_dict.items():
                # 只当"看起来是标量 metric"的键,把 grid / gate_status 排掉
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    names.add(k)
    return sorted(names)


__all__ = [
    "HistorySnapshot",
    "load_history",
    "metric_trend",
    "list_scenes",
    "list_metrics",
]
