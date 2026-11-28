"""ui/observe.py —— AnchorWorld 实验观察台（零额外依赖）。

扫描 outputs/，提供预览 / 锚点 / 权重 / 日志，并嵌入 splat viewer。

用法:
    python -m ui.observe                 # http://localhost:7862
    python -m ui.observe --port 7862
"""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
PREVIEW_VIEW_ORDER = (
    "top", "high", "oblique", "oblique2", "low", "side", "side_neg", "front", "back",
)
VIEWER_PORT = 8000

_viewer_proc: subprocess.Popen | None = None
_viewer_lock = threading.Lock()


def _fmt_bytes(n: int | float) -> str:
    n = float(n)
    for unit, thresh in (("TB", 1024**4), ("GB", 1024**3), ("MB", 1024**2), ("KB", 1024)):
        if n >= thresh:
            return f"{n / thresh:.1f} {unit}"
    return f"{int(n)} B"


def _dir_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += (Path(root) / fn).stat().st_size
            except OSError:
                pass
    return total


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size if path.is_file() else 0
    except OSError:
        return 0


def _run_size_breakdown(run: Path) -> dict[str, Any]:
    """Per-run disk usage for space management."""
    parts: list[dict[str, Any]] = []

    def add(label: str, path: Path, *, optional: bool = True) -> None:
        if path.is_file():
            b = _file_size(path)
        elif path.is_dir():
            b = _dir_size(path)
        else:
            if optional:
                return
            b = 0
        if b <= 0 and optional:
            return
        parts.append({"label": label, "path": str(path.relative_to(run)) if path != run else ".", "bytes": b})

    add("gaussians_scene.ply", run / "gaussians_scene.ply")
    add("gaussians_scene.splat", run / "gaussians_scene.splat")
    add("cache/", run / "cache")
    add("previews/", run / "previews")
    add("previews_ss/", run / "previews_ss")
    add("previews_anchors/", run / "previews_anchors")
    add("previews_detail/", run / "previews_detail")
    add("anchors/", run / "anchors")
    add("debug/", run / "debug")
    # per-window dirs
    win_bytes = 0
    win_n = 0
    for w in sorted(run.glob("win_*")):
        if w.is_dir():
            win_bytes += _dir_size(w)
            win_n += 1
    if win_n:
        parts.append({"label": f"win_* ({win_n})", "path": "win_*", "bytes": win_bytes})
    add("run.log", run / "run.log")

    accounted = sum(p["bytes"] for p in parts)
    total = _dir_size(run)
    other = max(0, total - accounted)
    if other > 1024:
        parts.append({"label": "other", "path": "*", "bytes": other})
    parts.sort(key=lambda x: x["bytes"], reverse=True)
    return {
        "total_bytes": total,
        "total_human": _fmt_bytes(total),
        "parts": [
            {**p, "human": _fmt_bytes(p["bytes"]), "pct": round(100.0 * p["bytes"] / total, 1) if total else 0}
            for p in parts
        ],
    }


def _normalize_decode_mode(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if not s:
        return None
    # scene meta mode strings
    aliases = {
        "latent_multidiffusion_voronoi_decode": "voronoi",
        "latent_multidiffusion_tile_exclusive_decode": "tile",
        "latent_multidiffusion_tile_decode": "tile",
        "latent_multidiffusion_overlap_decode": "overlap",
        "latent_multidiffusion_core_halo_decode": "core_halo",
        "latent_multidiffusion_global_decode": "global",
        "latent_multidiffusion_center_blend_decode": "center_blend",
        "tile_exclusive": "tile",
        "nonoverlap": "tile",
    }
    if s in aliases:
        return aliases[s]
    for key in ("voronoi", "overlap", "core_halo", "global", "tile"):
        if key in s:
            return key
    return s


def _infer_decode_mode(run: Path) -> dict[str, Any]:
    """Resolve decode method for a run (actual meta preferred, else config)."""
    meta = _load_json(run / "gaussians_scene_meta.json") or {}
    cfg = _load_json(run / "config.json")
    if cfg is None:
        cfg = _load_json(ROOT / "configs" / f"{run.name}.json") or {}
    morph = cfg.get("morphing") if isinstance(cfg, dict) else None
    aw = cfg.get("anchorworld") if isinstance(cfg, dict) else None
    morph = morph if isinstance(morph, dict) else {}
    aw = aw if isinstance(aw, dict) else {}

    cfg_raw = morph.get("decode_mode") or aw.get("decode_mode")
    meta_raw = meta.get("decode") or meta.get("mode")

    if not meta_raw:
        for wdir in sorted(run.glob("win_*")):
            if not wdir.is_dir():
                continue
            winfo = _load_json(wdir / "window_info.json") or {}
            if winfo.get("decode"):
                meta_raw = winfo["decode"]
                break

    actual = _normalize_decode_mode(meta_raw)
    requested = _normalize_decode_mode(cfg_raw)
    # Pipeline default is voronoi when config omits decode_mode.
    decode = actual or requested or "voronoi"
    if actual:
        source = "meta"
    elif requested:
        source = "config"
    else:
        source = "default"
    return {
        "decode_mode": decode,
        "decode_mode_requested": requested,
        "decode_mode_source": source,
    }


def _normalize_cond_fusion(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if not s:
        return None
    if s in ("ot", "optimal_transport", "optimal-transport", "wasserstein"):
        return "ot"
    if s in ("blend", "interp", "interpolation", "eq4", "velocity_blend"):
        return "blend"
    return s


def _infer_cond_fusion(run: Path) -> dict[str, Any]:
    """Resolve condition-fusion method: blend (插值) vs ot (最优传输)."""
    method = _load_json(run / "debug" / "method.json") or {}
    plan = _load_json(run / "debug" / "anchorworld_plan.json") or {}
    meta = _load_json(run / "gaussians_scene_meta.json") or {}
    cfg = _load_json(run / "config.json")
    if cfg is None:
        cfg = _load_json(ROOT / "configs" / f"{run.name}.json") or {}
    morph = cfg.get("morphing") if isinstance(cfg, dict) else None
    morph = morph if isinstance(morph, dict) else {}

    name = run.name.lower()
    name_guess = None
    if "_ot" in name or name.endswith("-ot"):
        name_guess = "ot"
    elif "_blend" in name:
        name_guess = "blend"

    for src, raw in (
        ("method", method.get("cond_fusion")),
        ("plan", plan.get("cond_fusion")),
        ("meta", meta.get("cond_fusion")),
        ("config", morph.get("cond_fusion")),
        ("name", name_guess),
    ):
        fusion = _normalize_cond_fusion(raw)
        if fusion:
            label = {"blend": "插值", "ot": "最优传输"}.get(fusion, fusion)
            return {
                "cond_fusion": fusion,
                "cond_fusion_label": label,
                "cond_fusion_source": src,
            }
    return {
        "cond_fusion": "blend",
        "cond_fusion_label": "插值",
        "cond_fusion_source": "default",
    }


def _list_runs() -> list[dict[str, Any]]:
    if not OUTPUTS.is_dir():
        return []
    running_names = _running_build_out_names()
    runs = []
    for p in OUTPUTS.iterdir():
        if not p.is_dir():
            continue
        has_scene = (p / "gaussians_scene.ply").exists() or (p / "gaussians_scene.splat").exists()
        has_plan = (p / "debug" / "anchorworld_plan.json").exists()
        has_cfg = (p / "config.json").exists()
        # Include in-progress runs that only have config/anchors so far.
        if not (has_scene or has_plan or has_cfg):
            continue
        mtime = p.stat().st_mtime
        total = _dir_size(p)
        ply_b = _file_size(p / "gaussians_scene.ply")
        splat_b = _file_size(p / "gaussians_scene.splat")
        cache_b = _dir_size(p / "cache")
        decode_info = _infer_decode_mode(p)
        fusion_info = _infer_cond_fusion(p)
        # Fast path for finished / purged runs: skip heavy log parse on refresh.
        if has_scene and p.name not in running_names:
            progress = {
                "status": "done",
                "status_label": "已完成",
                "running": False,
                "stage_label": "完成",
                "pct": 100.0,
                "poll_ms": None,
                "gaussian_purged": False,
            }
        elif (not has_scene) and _is_gaussian_purged(p) and p.name not in running_names:
            progress = {
                "status": "purged",
                "status_label": "已清高斯",
                "running": False,
                "stage_label": "已清高斯",
                "pct": 100.0,
                "poll_ms": None,
                "gaussian_purged": True,
            }
        else:
            progress = _infer_run_progress(p, running_names)
        runs.append(
            {
                "name": p.name,
                "mtime": mtime,
                "total_bytes": total,
                "total_human": _fmt_bytes(total),
                "size_mb": round(total / (1024 * 1024), 1),  # back-compat
                "ply_bytes": ply_b,
                "ply_human": _fmt_bytes(ply_b) if ply_b else None,
                "splat_bytes": splat_b,
                "splat_human": _fmt_bytes(splat_b) if splat_b else None,
                "cache_bytes": cache_b,
                "cache_human": _fmt_bytes(cache_b) if cache_b else None,
                "has_splat": splat_b > 0,
                "has_ply": ply_b > 0,
                "has_previews": _has_any_previews(p),
                "gaussian_purged": bool(progress.get("gaussian_purged")),
                "status": progress.get("status"),
                "status_label": progress.get("status_label"),
                "progress_pct": progress.get("pct"),
                "progress_stage": progress.get("stage_label"),
                "running": bool(progress.get("running")),
                **decode_info,
                **fusion_info,
            }
        )
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return runs


def _outputs_disk_summary(runs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    runs = runs if runs is not None else _list_runs()
    total = sum(int(r.get("total_bytes") or 0) for r in runs)
    try:
        usage = os.statvfs(str(OUTPUTS if OUTPUTS.exists() else ROOT))
        free = usage.f_bavail * usage.f_frsize
        capacity = usage.f_blocks * usage.f_frsize
    except OSError:
        free = capacity = 0
    return {
        "runs": len(runs),
        "outputs_bytes": total,
        "outputs_human": _fmt_bytes(total),
        "disk_free_bytes": free,
        "disk_free_human": _fmt_bytes(free) if free else "?",
        "disk_total_bytes": capacity,
        "disk_total_human": _fmt_bytes(capacity) if capacity else "?",
    }


def _safe_run_dir(name: str) -> Path | None:
    """Resolve an outputs/<name> directory; reject path traversal."""
    if not name or not isinstance(name, str):
        return None
    name = name.strip()
    if not name or name in (".", "..") or "/" in name or "\\" in name or Path(name).name != name:
        return None
    if not OUTPUTS.is_dir():
        return None
    root = OUTPUTS.resolve()
    candidate = (OUTPUTS / name).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    if not candidate.is_dir():
        return None
    return candidate


# Heavy Gaussian / decode products removed by "整理空间". Keep config, anchors,
# previews*, debug, meta, logs, and cache (latents for optional re-decode).
_GAUSSIAN_PURGE_ROOT_FILES = (
    "gaussians_scene.ply",
    "gaussians_scene.splat",
)


def _purge_gaussian_products(run: Path) -> tuple[int, list[str]]:
    """Remove Gaussian scene + per-window mesh products. Returns (freed_bytes, paths)."""
    freed = 0
    removed: list[str] = []

    def _unlink(path: Path) -> None:
        nonlocal freed
        if not path.is_file():
            return
        try:
            freed += path.stat().st_size
            path.unlink()
            removed.append(str(path.relative_to(run)))
        except OSError:
            raise

    def _rmtree(path: Path) -> None:
        nonlocal freed
        if not path.is_dir():
            return
        try:
            freed += _dir_size(path)
            shutil.rmtree(path)
            removed.append(str(path.relative_to(run)) + "/")
        except OSError:
            raise

    for name in _GAUSSIAN_PURGE_ROOT_FILES:
        _unlink(run / name)
    # Any other top-level gaussian dumps (legacy names).
    for path in run.glob("*.ply"):
        _unlink(path)
    for path in run.glob("*.splat"):
        _unlink(path)
    # Per-window decode dirs (mesh.ply etc.); not needed once scene is gone.
    for wdir in sorted(run.glob("win_*")):
        if wdir.is_dir():
            _rmtree(wdir)

    marker = run / ".gaussian_purged"
    try:
        marker.write_text(
            "gaussian products removed; config/previews/cache kept\n",
            encoding="utf-8",
        )
    except OSError:
        pass
    return freed, removed


def _is_gaussian_purged(run: Path) -> bool:
    """True when scene Gaussians are gone but the run shell (config/previews) remains."""
    has_scene = (run / "gaussians_scene.ply").is_file() or (run / "gaussians_scene.splat").is_file()
    if has_scene:
        return False
    if (run / ".gaussian_purged").is_file():
        return True
    has_keep = (
        (run / "config.json").is_file()
        or (run / "debug" / "anchorworld_plan.json").is_file()
        or _has_any_previews(run)
    )
    return has_keep


def _delete_runs(names: list[str]) -> dict[str, Any]:
    """Purge Gaussian products under outputs/<run>/; keep config and screenshots."""
    purged: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw in names:
        name = str(raw).strip()
        if not name or name in seen:
            continue
        seen.add(name)
        run = _safe_run_dir(name)
        if run is None:
            errors.append({"name": name, "error": "not found or invalid"})
            continue
        try:
            before = _dir_size(run)
            freed, removed = _purge_gaussian_products(run)
            if not removed and freed == 0:
                # Still mark / report — maybe already purged.
                if not _is_gaussian_purged(run):
                    errors.append({"name": name, "error": "no gaussian products found"})
                    continue
            after = _dir_size(run)
            purged.append(
                {
                    "name": name,
                    "freed_bytes": freed if freed else max(0, before - after),
                    "freed_human": _fmt_bytes(freed if freed else max(0, before - after)),
                    "removed": removed,
                    "kept_bytes": after,
                    "kept_human": _fmt_bytes(after),
                }
            )
        except OSError as e:
            errors.append({"name": name, "error": str(e)})
    runs = _list_runs()
    return {
        "ok": len(errors) == 0,
        "deleted": purged,  # back-compat key for older UI callers
        "purged": purged,
        "errors": errors,
        "freed_bytes": sum(d["freed_bytes"] for d in purged),
        "freed_human": _fmt_bytes(sum(d["freed_bytes"] for d in purged)),
        "disk": _outputs_disk_summary(runs),
        "runs": runs,
    }


def _load_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _find_run_log(run: Path) -> Path | None:
    """Prefer in-run log, then sibling outputs/<name>.log used by tmux tees."""
    cands: list[Path] = [
        run / "run.log",
        OUTPUTS / f"{run.name}.log",
        OUTPUTS / f"{run.name}_rerun.log",
    ]
    try:
        for p in OUTPUTS.glob(f"{run.name}*.log"):
            if p.is_file() and p not in cands:
                cands.append(p)
    except OSError:
        pass
    existing = [p for p in cands if p.is_file()]
    if not existing:
        return None
    existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return existing[0]


def _read_text_tail(path: Path, max_lines: int = 120, max_bytes: int = 200_000) -> str:
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    if len(data) > max_bytes:
        data = data[-max_bytes:]
    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    return "\n".join(lines[-max_lines:])


def _running_build_out_names() -> set[str]:
    """Out-dir basenames currently targeted by build_anchorworld processes."""
    found: set[str] = set()
    try:
        for ent in Path("/proc").iterdir():
            if not ent.name.isdigit():
                continue
            try:
                raw = (ent / "cmdline").read_bytes()
            except OSError:
                continue
            cmd = raw.replace(b"\x00", b" ").decode("utf-8", errors="replace")
            if "build_anchorworld" not in cmd:
                continue
            # Prefer the python argv --out, ignore shell wrappers still holding $OUT.
            m = re.search(r"--out(?:\s+|=)(\S+)", cmd)
            if not m:
                continue
            out = m.group(1).rstrip("/")
            if "$" in out or "{" in out:
                continue
            name = Path(out).name
            if name and name not in (".", ".."):
                found.add(name)
    except OSError:
        pass
    return found


def _is_build_running_for(run_name: str, running_names: set[str] | None = None) -> bool:
    names = running_names if running_names is not None else _running_build_out_names()
    return run_name in names


def _parse_progress_from_log(log_text: str) -> dict[str, Any]:
    """Extract stage / percent from build log (incl. tqdm lines)."""
    stage = "starting"
    stage_label = "启动中"
    pct: float | None = None
    step: str | None = None
    detail = ""
    failed = False
    done = False

    # Use last matching tqdm / milestone (logs append; last wins).
    ss_re = re.compile(r"SS-MD:\s+(\d+)%\|.*?(\d+)/(\d+)", re.IGNORECASE)
    slat_re = re.compile(r"SLAT-MD:\s+(\d+)%\|.*?(\d+)/(\d+)", re.IGNORECASE)
    # also bare "SS Multidiffusion steps="
    for line in log_text.splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if "[done]" in low or s.startswith("[done]"):
            done = True
            stage = "done"
            stage_label = "完成"
            pct = 100.0
            detail = s
            continue
        if "traceback" in low or "error:" in low or "runtimeerror" in low:
            # don't mark failed on FutureWarning lines
            if "futurewarning" in low or "deprecated" in low:
                continue
            if "traceback (most recent call last)" in low or low.startswith("error:") or "runtimeerror" in low:
                failed = True
                stage = "failed"
                stage_label = "失败"
                detail = s[:200]
        if "loading trellis" in low:
            stage, stage_label, pct = "load", "加载 TRELLIS", 5.0
            detail = s
        elif "encoding" in low and "anchor" in low:
            stage, stage_label, pct = "encode", "编码 anchors", 10.0
            detail = s
        elif "precomputed ot" in low or "cond_fusion=ot" in low and "strict" in low:
            stage, stage_label = "ot", "OT 条件预计算"
            pct = pct or 12.0
            detail = s
        m = ss_re.search(s)
        if m:
            stage, stage_label = "ss", "SS Multidiffusion"
            pct = float(m.group(1))
            step = f"{m.group(2)}/{m.group(3)}"
            # map SS 0-100 → overall ~15-45
            detail = f"SS {step} ({pct:.0f}%)"
            continue
        m = slat_re.search(s)
        if m:
            stage, stage_label = "slat", "SLAT Multidiffusion"
            pct = float(m.group(1))
            step = f"{m.group(2)}/{m.group(3)}"
            detail = f"SLAT {step} ({pct:.0f}%)"
            continue
        if "decode" in low and ("tile" in low or "voronoi" in low or "window" in low or "slat" in low):
            if stage in ("slat", "ss", "encode", "load", "ot", "starting"):
                stage, stage_label = "decode", "解码 windows"
                detail = s[:200]
        if re.search(r"win[_\s].*decode|decoding window|tile_exclusive|decode_slat", low):
            stage, stage_label = "decode", "解码 windows"
            detail = s[:200]
        if "render" in low and ("preview" in low or "→" in s or "->" in s):
            stage, stage_label = "preview", "渲染预览"
            pct = 95.0
            detail = s[:200]
        if "gaussians_scene.ply" in low and ("wrote" in low or "saved" in low or "→" in s):
            stage, stage_label = "finalize", "写出场景"
            pct = 90.0

    # overall rough percent when we only have stage-local pct
    overall = None
    if done:
        overall = 100.0
    elif stage == "ss" and pct is not None:
        overall = 15.0 + 0.30 * pct
    elif stage == "slat" and pct is not None:
        overall = 45.0 + 0.35 * pct
    elif stage == "decode":
        overall = 82.0
    elif stage == "preview":
        overall = 95.0
    elif stage == "encode":
        overall = 10.0
    elif stage == "load":
        overall = 5.0
    elif stage == "ot":
        overall = 12.0
    elif failed:
        overall = pct

    return {
        "stage": stage,
        "stage_label": stage_label,
        "pct": round(overall, 1) if overall is not None else None,
        "step": step,
        "detail": detail,
        "failed": failed,
        "done_marker": done,
    }


def _list_windows(run: Path, run_name: str) -> list[dict[str, Any]]:
    wins: list[dict[str, Any]] = []
    for wdir in sorted(run.glob("win_*")):
        if not wdir.is_dir():
            continue
        tag = wdir.name[len("win_") :]
        info = _load_json(wdir / "window_info.json") or {}
        mesh = wdir / "mesh.ply"
        wins.append(
            {
                "tag": tag,
                "name": wdir.name,
                "has_mesh": mesh.is_file(),
                "mesh_bytes": _file_size(mesh) if mesh.is_file() else 0,
                "mesh_human": _fmt_bytes(_file_size(mesh)) if mesh.is_file() else None,
                "mesh_url": f"/files/{run_name}/{wdir.name}/mesh.ply" if mesh.is_file() else None,
                "decode": info.get("decode"),
                "num_gaussians": info.get("num_gaussians")
                or info.get("num_gaussians_kept")
                or info.get("num_kept"),
            }
        )
    return wins


def _infer_run_progress(run: Path, running_names: set[str] | None = None) -> dict[str, Any]:
    """Live status for Lab progressive display."""
    plan = _load_json(run / "debug" / "anchorworld_plan.json") or {}
    windows_total = int(plan.get("num_windows") or 0)
    if not windows_total:
        wins_cfg = plan.get("windows")
        if isinstance(wins_cfg, list):
            windows_total = len(wins_cfg)
    windows = _list_windows(run, run.name)
    windows_done = sum(1 for w in windows if w.get("has_mesh"))
    has_scene = (run / "gaussians_scene.ply").is_file() or (run / "gaussians_scene.splat").is_file()
    has_previews = _has_any_previews(run)

    log_path = _find_run_log(run)
    log_text = _read_text_tail(log_path, max_lines=200) if log_path else ""
    parsed = _parse_progress_from_log(log_text) if log_text else {
        "stage": "pending",
        "stage_label": "等待产物",
        "pct": None,
        "step": None,
        "detail": "",
        "failed": False,
        "done_marker": False,
    }

    running_proc = _is_build_running_for(run.name, running_names)
    log_age = None
    if log_path and log_path.is_file():
        try:
            log_age = time.time() - log_path.stat().st_mtime
        except OSError:
            log_age = None

    # Refine decode stage percent from window count
    if windows_total > 0 and windows_done > 0 and not has_scene:
        parsed["stage"] = "decode"
        parsed["stage_label"] = "解码 windows"
        parsed["pct"] = round(80.0 + 15.0 * windows_done / windows_total, 1)
        parsed["step"] = f"{windows_done}/{windows_total}"
        parsed["detail"] = f"已解码 {windows_done}/{windows_total} 窗"

    purged = (not has_scene) and _is_gaussian_purged(run)

    if has_scene and has_previews and not running_proc:
        status = "done"
        parsed["stage"] = "done"
        parsed["stage_label"] = "完成"
        parsed["pct"] = 100.0
    elif has_scene and running_proc:
        status = "running"
        parsed["stage_label"] = parsed.get("stage_label") or "收尾中"
        parsed["pct"] = parsed.get("pct") or 92.0
    elif has_scene:
        status = "done"
        parsed["stage_label"] = "场景已生成"
        parsed["pct"] = parsed.get("pct") or 92.0
    elif purged and not running_proc:
        status = "purged"
        parsed["stage"] = "purged"
        parsed["stage_label"] = "已清高斯"
        parsed["pct"] = 100.0
        parsed["detail"] = "ply/splat 已删，config 与预览仍在"
    elif parsed.get("failed") and not running_proc:
        status = "failed"
    elif running_proc or (log_age is not None and log_age < 90 and not has_scene):
        status = "running"
    elif (run / "config.json").is_file() and not has_scene:
        status = "stale" if (log_age is not None and log_age > 300) else "pending"
    else:
        status = "done" if has_scene else "pending"

    status_label = {
        "running": "进行中",
        "done": "已完成",
        "failed": "失败",
        "pending": "准备中",
        "stale": "中断/过期",
        "purged": "已清高斯",
    }.get(status, status)

    return {
        "status": status,
        "status_label": status_label,
        "running": status == "running",
        "stage": parsed.get("stage"),
        "stage_label": parsed.get("stage_label"),
        "pct": parsed.get("pct"),
        "step": parsed.get("step"),
        "detail": parsed.get("detail") or "",
        "windows_done": windows_done,
        "windows_total": windows_total or None,
        "has_scene": has_scene,
        "has_previews": has_previews,
        "gaussian_purged": purged,
        "log_name": log_path.name if log_path else None,
        "log_age_s": round(log_age, 1) if log_age is not None else None,
        "poll_ms": 3000 if status == "running" else (8000 if status == "pending" else None),
    }


def _preview_view_name(filename: str) -> str:
    stem = Path(filename).stem
    if "_" in stem:
        return stem.rsplit("_", 1)[-1]
    return stem


def _discover_previews(run: Path, run_name: str, *, subdir: str = "previews") -> dict[str, str]:
    previews: dict[str, str] = {}
    prev_dir = run / subdir
    if not prev_dir.is_dir():
        return previews
    for p in sorted(prev_dir.glob("*.png")):
        view = _preview_view_name(p.name)
        previews[view] = f"/files/{run_name}/{subdir}/{p.name}"
    return dict(
        sorted(
            previews.items(),
            key=lambda kv: (
                PREVIEW_VIEW_ORDER.index(kv[0]) if kv[0] in PREVIEW_VIEW_ORDER else 99,
                kv[0],
            ),
        )
    )


# 由专门面板处理的目录；其余 previews* 目录（previews_ringfix / previews_hi / …）
# 一律按通用分组展示，新增预览目录不再需要改这里。
_KNOWN_PREVIEW_SUBDIRS = ("previews", "previews_ss", "previews_anchors", "previews_detail")


def _has_any_previews(run: Path) -> bool:
    for d in run.glob("previews*"):
        if d.is_dir() and any(d.glob("*.png")):
            return True
    return False


def _discover_preview_groups(run: Path, run_name: str) -> dict[str, dict[str, str]]:
    groups: dict[str, dict[str, str]] = {}
    for d in sorted(run.glob("previews*")):
        if not d.is_dir() or d.name in _KNOWN_PREVIEW_SUBDIRS:
            continue
        views = _discover_previews(run, run_name, subdir=d.name)
        if views:
            groups[d.name] = views
    return groups


def _discover_detail_previews(run: Path, run_name: str) -> tuple[list[dict[str, Any]], str | None]:
    """Close-up crops in ``previews_detail/{id}_{top|oblique}.png``."""
    folder = run / "previews_detail"
    if not folder.is_dir():
        return [], None
    manifest = _load_json(folder / "manifest.json") or {}
    labels: dict[str, str] = {}
    order: list[str] = []
    for region in manifest.get("regions") or []:
        if not isinstance(region, dict) or not region.get("id"):
            continue
        rid = str(region["id"])
        labels[rid] = str(region.get("label") or rid)
        order.append(rid)
    found: dict[str, dict[str, str]] = {}
    for p in sorted(folder.glob("*.png")):
        stem = p.stem
        view = None
        rid = None
        for suffix, name in (("_top", "top"), ("_oblique", "oblique")):
            if stem.endswith(suffix):
                rid = stem[: -len(suffix)]
                view = name
                break
        if not rid or not view:
            continue
        found.setdefault(rid, {})[view] = f"/files/{run_name}/previews_detail/{p.name}"
    for rid in found:
        if rid not in order:
            order.append(rid)
    items = []
    for rid in order:
        if rid not in found:
            continue
        items.append({
            "id": rid,
            "label": labels.get(rid, rid),
            "top": found[rid].get("top"),
            "oblique": found[rid].get("oblique"),
        })
    index = folder / "index.jpg"
    index_url = f"/files/{run_name}/previews_detail/index.jpg" if index.is_file() else None
    return items, index_url


def _render_detail_previews(run_name: str) -> dict[str, Any]:
    """Render close-up top/oblique crops into ``previews_detail/``."""
    run = OUTPUTS / run_name
    if not run.is_dir():
        return {"ok": False, "error": f"run not found: {run_name}"}
    if not (run / "gaussians_scene.ply").is_file():
        return {"ok": False, "error": "missing gaussians_scene.ply"}
    script = ROOT / "scripts" / "make_bary4_detail_montage.py"
    if not script.is_file():
        return {"ok": False, "error": f"missing {script}"}
    py = Path("/opt/conda/envs/smw/bin/python")
    if not py.is_file():
        py = Path(sys.executable)
    cmd = [str(py), str(script), "--run", run_name]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "render timed out (>600s)"}
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-800:]
        return {"ok": False, "error": err or f"exit {proc.returncode}"}
    details, index_url = _discover_detail_previews(run, run_name)
    return {
        "ok": True,
        "previews_detail": details,
        "previews_detail_index": index_url,
        "log": (proc.stdout or "").strip()[-500:],
    }


def _render_ss_previews(
    run_name: str,
    *,
    views: str = "top,high,oblique,oblique2,low,side,side_neg,front,back",
    res: int = 800,
) -> dict[str, Any]:
    """Generate SS voxel white-shell PNGs from cache/world_coords.pt."""
    run = OUTPUTS / run_name
    coords = run / "cache" / "world_coords.pt"
    if not run.is_dir():
        return {"ok": False, "error": f"run not found: {run_name}"}
    if not coords.is_file():
        return {"ok": False, "error": "missing cache/world_coords.pt（SS 尚未完成或未缓存）"}
    script = ROOT / "scripts" / "render_ss_voxel_previews.py"
    if not script.is_file():
        return {"ok": False, "error": f"missing {script}"}
    cmd = [
        sys.executable,
        str(script),
        "--run",
        str(run),
        "--views",
        views,
        "--res",
        str(int(res)),
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "render timed out (>600s)"}
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-800:]
        return {"ok": False, "error": err or f"exit {proc.returncode}"}
    ss = _discover_previews(run, run_name, subdir="previews_ss")
    return {"ok": True, "previews_ss": ss, "log": (proc.stdout or "").strip()[-500:]}


def _render_gs_previews(
    run_name: str,
    *,
    views: str = "top,oblique,side",
    res: int = 800,
    world_y_up: bool = True,
) -> dict[str, Any]:
    """Render Gaussian color PNGs (top / oblique / side) from gaussians_scene.ply."""
    run = OUTPUTS / run_name
    ply = run / "gaussians_scene.ply"
    if not run.is_dir():
        return {"ok": False, "error": f"run not found: {run_name}"}
    if not ply.is_file():
        return {"ok": False, "error": "missing gaussians_scene.ply"}
    script = ROOT / "scripts" / "render_tile_previews.py"
    if not script.is_file():
        return {"ok": False, "error": f"missing {script}"}
    out_dir = run / "previews"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(script),
        "--ply",
        str(ply),
        "--out",
        str(out_dir),
        "--views",
        views,
        "--res",
        str(int(res)),
    ]
    if world_y_up:
        cmd.extend(["--world_y_up", "True"])
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "render timed out (>600s)"}
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-800:]
        return {"ok": False, "error": err or f"exit {proc.returncode}"}
    prev = _discover_previews(run, run_name)
    return {"ok": True, "previews": prev, "log": (proc.stdout or "").strip()[-500:]}


def _render_anchor_box_previews(
    run_name: str,
    *,
    views: str = "top,oblique,side",
    res: int = 800,
    world_y_up: bool = True,
) -> dict[str, Any]:
    """Draw red boxes on anchor boards into ``previews_anchors/``."""
    run = OUTPUTS / run_name
    if not run.is_dir():
        return {"ok": False, "error": f"run not found: {run_name}"}
    if not (run / "gaussians_scene.ply").is_file():
        return {"ok": False, "error": "missing gaussians_scene.ply"}
    cfg = _load_json(run / "config.json") or {}
    if not (cfg.get("anchors") or []):
        return {"ok": False, "error": "config 无 anchors"}
    script = ROOT / "scripts" / "overlay_anchor_boxes.py"
    if not script.is_file():
        return {"ok": False, "error": f"missing {script}"}
    cmd = [
        sys.executable,
        str(script),
        "--run",
        str(run),
        "--views",
        views,
        "--res",
        str(int(res)),
    ]
    if world_y_up:
        cmd.extend(["--world_y_up", "True"])
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "render timed out (>600s)"}
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-800:]
        return {"ok": False, "error": err or f"exit {proc.returncode}"}
    prev = _discover_previews(run, run_name, subdir="previews_anchors")
    return {
        "ok": True,
        "previews_anchors": prev,
        "log": (proc.stdout or "").strip()[-500:],
    }


def _run_detail(name: str) -> dict[str, Any]:
    run = OUTPUTS / name
    if not run.is_dir():
        return {"error": f"run not found: {name}"}

    plan = _load_json(run / "debug" / "anchorworld_plan.json")
    cfg = _load_json(run / "config.json") or _load_json(ROOT / "configs" / f"{name}.json")
    meta = _load_json(run / "gaussians_scene_meta.json")

    previews = _discover_previews(run, name)
    previews_ss = _discover_previews(run, name, subdir="previews_ss")
    previews_anchors = _discover_previews(run, name, subdir="previews_anchors")
    previews_detail, previews_detail_index = _discover_detail_previews(run, name)
    preview_groups = _discover_preview_groups(run, name)
    has_ss_coords = (run / "cache" / "world_coords.pt").is_file()
    has_anchor_cfg = len((cfg or {}).get("anchors") or []) > 0

    anchors = []
    ad = run / "anchors"
    if ad.is_dir():
        for p in sorted(ad.glob("*.png")):
            anchors.append({"id": p.stem, "url": f"/files/{name}/anchors/{p.name}"})

    log_path = _find_run_log(run)
    log_tail = _read_text_tail(log_path, max_lines=120) if log_path else ""

    splat = run / "gaussians_scene.splat"
    ply = run / "gaussians_scene.ply"
    asset_name = splat.name if splat.is_file() else (ply.name if ply.is_file() else None)
    # Same-origin URL on the Lab port — avoid depending on :8000 (often firewalled).
    viewer_url = (
        f"/viewer/index.html?asset=/files/{name}/{asset_name}&max_points=400000"
        if asset_name
        else None
    )

    sizes = _run_size_breakdown(run)
    decode_info = _infer_decode_mode(run)
    fusion_info = _infer_cond_fusion(run)
    progress = _infer_run_progress(run, _running_build_out_names())
    windows = _list_windows(run, name)
    return {
        "name": name,
        "plan": plan,
        "config": cfg,
        "meta": meta,
        "previews": previews,
        "previews_ss": previews_ss,
        "previews_anchors": previews_anchors,
        "previews_detail": previews_detail,
        "previews_detail_index": previews_detail_index,
        "preview_groups": preview_groups,
        "has_ss_coords": has_ss_coords,
        "has_anchor_cfg": has_anchor_cfg,
        "anchors": anchors,
        "windows": windows,
        "progress": progress,
        "log_tail": log_tail,
        "log_file": log_path.name if log_path else None,
        "viewer_url": viewer_url,
        "sizes": sizes,
        "files": {
            "ply": (run / "gaussians_scene.ply").is_file(),
            "splat": (run / "gaussians_scene.splat").is_file(),
            "ply_bytes": _file_size(run / "gaussians_scene.ply"),
            "splat_bytes": _file_size(run / "gaussians_scene.splat"),
            "world_coords": has_ss_coords,
        },
        **decode_info,
        **fusion_info,
    }


def _host_for_client() -> str:
    # Prefer the request Host later; fallback for API built without req.
    return os.environ.get("SMW_PUBLIC_HOST", "localhost")


def _ensure_viewer() -> None:
    global _viewer_proc
    with _viewer_lock:
        if _viewer_proc is not None and _viewer_proc.poll() is None:
            return
        try:
            import socket

            with socket.create_connection(("127.0.0.1", VIEWER_PORT), timeout=0.25):
                return
        except OSError:
            pass
        cmd = [
            sys.executable,
            str(ROOT / "viewer" / "serve.py"),
            "--port",
            str(VIEWER_PORT),
            "--root",
            str(ROOT),
            "--asset-root",
            str(OUTPUTS),
        ]
        _viewer_proc = subprocess.Popen(
            cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        time.sleep(0.5)


def _safe_under(root: Path, rel: str) -> Path | None:
    candidate = (root / rel).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


LAB_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>AnchorWorld Lab</title>
<style>
  :root {
    --bg: #0f1218;
    --panel: #171b24;
    --line: #2a3140;
    --text: #e8ecf4;
    --muted: #9aa3b5;
    --accent: #5eb1ff;
    --volcano: #e85d04;
    --snow: #4cc9f0;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%;
    background: var(--bg); color: var(--text);
    font: 14px/1.45 "IBM Plex Sans", "Segoe UI", system-ui, sans-serif;
  }
  header {
    display: flex; align-items: center; gap: 16px;
    padding: 14px 20px; border-bottom: 1px solid var(--line);
    background: linear-gradient(180deg, #1a2030, var(--bg));
  }
  header h1 { margin: 0; font-size: 18px; letter-spacing: 0.02em; font-weight: 600; }
  header .sub { color: var(--muted); font-size: 12px; }
  header button {
    margin-left: auto; background: var(--panel); color: var(--text);
    border: 1px solid var(--line); border-radius: 6px; padding: 6px 12px; cursor: pointer;
  }
  header button:hover { border-color: var(--accent); color: var(--accent); }
  .layout {
    display: grid;
    grid-template-columns: 260px 1fr;
    height: calc(100% - 58px);
  }
  aside {
    border-right: 1px solid var(--line); overflow: auto; padding: 12px;
    background: var(--panel);
  }
  aside h2 {
    margin: 0 0 8px; font-size: 12px; color: var(--muted);
    text-transform: uppercase; letter-spacing: .08em;
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
  }
  aside h2 .manage-toggle {
    text-transform: none; letter-spacing: 0; font-size: 11px;
    background: transparent; color: var(--muted); border: 1px solid var(--line);
    border-radius: 6px; padding: 2px 8px; cursor: pointer; font-weight: 500;
  }
  aside h2 .manage-toggle:hover { border-color: var(--accent); color: var(--accent); }
  aside.managing h2 .manage-toggle {
    border-color: #5a2a2a; color: #ff8a8a; background: #2a1518;
  }
  .runs-toolbar {
    display: none; flex-wrap: wrap; gap: 6px; margin: 0 0 10px;
  }
  aside.managing .runs-toolbar { display: flex; }
  .runs-toolbar button {
    background: #0a0c10; color: var(--muted); border: 1px solid var(--line);
    border-radius: 6px; padding: 4px 8px; font-size: 11px; cursor: pointer;
  }
  .runs-toolbar button:hover { border-color: var(--accent); color: var(--accent); }
  .runs-toolbar button.danger:hover { border-color: #ff6b6b; color: #ff6b6b; }
  .run-row {
    display: flex; align-items: stretch; gap: 4px; margin-bottom: 6px;
  }
  .run-row .run-check,
  .run-row .run-del { display: none; }
  aside.managing .run-row .run-check {
    display: flex; flex: none; align-items: center; padding: 0 2px; cursor: pointer;
  }
  aside.managing .run-row .run-del { display: block; }
  .run-row .run-check input { accent-color: var(--accent); width: 14px; height: 14px; cursor: pointer; }
  .run {
    flex: 1; min-width: 0; display: block; text-align: left;
    background: transparent; color: var(--text); border: 1px solid transparent;
    border-radius: 8px; padding: 10px; cursor: pointer;
  }
  .run-row:hover .run { background: #1f2633; }
  .run-row.active .run { border-color: var(--accent); background: #1c2738; }
  .run .name { font-weight: 600; font-size: 13px; word-break: break-all; }
  .run .meta { color: var(--muted); font-size: 11px; margin-top: 4px; }
  .decode-badge {
    display: inline-block; margin-top: 5px;
    font-size: 10px; font-weight: 600; letter-spacing: .04em;
    padding: 2px 7px; border-radius: 4px;
    background: #243044; color: #9ec5ff; border: 1px solid #355074;
    font-variant-numeric: tabular-nums; text-transform: none;
  }
  .decode-badge.decode-voronoi { background: #1e2a22; color: #8fd4a0; border-color: #2f5a3c; }
  .decode-badge.decode-tile { background: #2a2438; color: #c4b5fd; border-color: #4c3d6e; }
  .decode-badge.decode-overlap { background: #2a2418; color: #ffd166; border-color: #6a5520; }
  .decode-badge.decode-core_halo { background: #241820; color: #f9a8d4; border-color: #6b3a55; }
  .decode-badge.decode-unknown { background: #1a1d24; color: var(--muted); border-color: var(--line); }
  .fusion-badge {
    display: inline-block; margin-top: 5px; margin-right: 6px;
    font-size: 10px; font-weight: 600; letter-spacing: .04em;
    padding: 2px 7px; border-radius: 4px;
    background: #243044; color: #9ec5ff; border: 1px solid #355074;
  }
  .fusion-badge.fusion-blend { background: #1e2a38; color: #7dd3fc; border-color: #2a5a7a; }
  .fusion-badge.fusion-ot { background: #2a1f38; color: #e9d5ff; border-color: #5b3d7a; }
  .status-badge {
    display: inline-block; margin-top: 5px; margin-right: 6px;
    font-size: 10px; font-weight: 600; letter-spacing: .04em;
    padding: 2px 7px; border-radius: 4px; border: 1px solid var(--line);
  }
  .status-badge.status-running { background: #1a2a18; color: #9ae6b4; border-color: #2f6b3c; }
  .status-badge.status-done { background: #1a2030; color: var(--muted); border-color: var(--line); }
  .status-badge.status-failed { background: #2a1518; color: #ff8a8a; border-color: #5a2a2a; }
  .status-badge.status-pending, .status-badge.status-stale {
    background: #2a2418; color: #ffd166; border-color: #6a5520;
  }
  .status-badge.status-purged {
    background: #1a2228; color: #8ab4c8; border-color: #3a5560;
  }
  .progress-card {
    background: var(--panel); border: 1px solid var(--line); border-radius: 10px;
    padding: 12px 14px; margin: 10px 0 14px;
  }
  .progress-card .prog-head {
    display: flex; flex-wrap: wrap; align-items: baseline; gap: 10px; margin-bottom: 8px;
  }
  .progress-card .prog-head strong { font-size: 14px; }
  .progress-card .prog-meta { color: var(--muted); font-size: 12px; }
  .progress-track {
    height: 10px; background: #0a0c10; border-radius: 999px; overflow: hidden;
    border: 1px solid var(--line);
  }
  .progress-track > i {
    display: block; height: 100%; width: 0%;
    background: linear-gradient(90deg, #2b6cb0, #5eb1ff, #9ae6b4);
    transition: width .4s ease;
  }
  .progress-track.indeterminate > i {
    width: 35% !important;
    animation: prog-slide 1.2s ease-in-out infinite;
  }
  @keyframes prog-slide {
    0% { transform: translateX(-120%); }
    100% { transform: translateX(320%); }
  }
  .win-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(110px, 1fr));
    gap: 8px; margin-top: 8px;
  }
  .win-chip {
    background: #0a0c10; border: 1px solid var(--line); border-radius: 8px;
    padding: 8px; font-size: 11px; color: var(--muted);
  }
  .win-chip.ready { border-color: #2f6b3c; color: #9ae6b4; }
  .win-chip .tag { color: var(--text); font-weight: 600; display: block; margin-bottom: 4px; }
  .run-del {
    flex: none; width: 28px; align-self: stretch;
    background: transparent; color: var(--muted); border: 1px solid transparent;
    border-radius: 8px; cursor: pointer; font-size: 16px; line-height: 1;
  }
  .run-del:hover { color: #ff6b6b; border-color: #5a2a2a; background: #2a1518; }
  main { overflow: auto; padding: 16px 20px 28px; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
  .grid-previews { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; }
  .section-label {
    font-size: 13px; font-weight: 600; color: var(--fg);
    margin: 4px 0 8px; letter-spacing: 0.02em;
  }
  .hint-box {
    font-size: 12px; line-height: 1.45; color: var(--muted);
    background: rgba(88, 166, 255, 0.08); border: 1px solid rgba(88, 166, 255, 0.25);
    border-radius: 8px; padding: 10px 12px; margin: 0 0 10px;
  }
  .hint-box b { color: var(--fg); font-weight: 600; }
  .pair-row { margin: 0 0 14px; }
  .pair-row > h3 {
    margin: 0 0 6px; font-size: 12px; color: var(--muted);
    text-transform: uppercase; letter-spacing: 0.04em;
  }
  .pair-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 10px;
  }
  @media (max-width: 900px) { .pair-grid { grid-template-columns: 1fr; } }
  .pair-cell {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; overflow: hidden; padding: 0 0 8px;
  }
  .pair-tag {
    font-size: 11px; color: var(--muted); padding: 8px 10px 4px;
  }
  .pair-cell img {
    width: 100%; display: block; cursor: zoom-in; background: #0d0d10;
  }
  .card {
    background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 10px;
  }
  .card h3 { margin: 0 0 8px; font-size: 12px; color: var(--muted); font-weight: 500; text-transform: uppercase; letter-spacing: .06em; }
  .card img, .anchors img, img.zoomable {
    width: 100%; height: 280px; object-fit: contain; background: #0a0c10;
    border-radius: 6px; display: block; cursor: zoom-in;
    transition: outline-color .15s ease;
  }
  .card img:hover, .anchors img:hover { outline: 1px solid var(--accent); outline-offset: 1px; }
  .row2 { display: grid; grid-template-columns: 340px 1fr; gap: 12px; margin-top: 12px; }
  .anchors { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .anchors figure { margin: 0; }
  .anchors img { height: 140px; }
  .anchors figcaption { font-size: 11px; color: var(--muted); text-align: center; margin-top: 4px; }
  /* lightbox */
  #lightbox {
    display: none; position: fixed; inset: 0; z-index: 1000;
    background: rgba(5, 8, 14, 0.92); backdrop-filter: blur(6px);
    align-items: center; justify-content: center; flex-direction: column;
    padding: 24px; cursor: zoom-out;
  }
  #lightbox.open { display: flex; }
  #lightbox img {
    max-width: min(96vw, 1600px); max-height: calc(100vh - 72px);
    width: auto; height: auto; object-fit: contain;
    border-radius: 8px; box-shadow: 0 12px 48px rgba(0,0,0,.55);
    cursor: default; background: #0a0c10;
  }
  #lightbox .lb-cap {
    margin-top: 12px; color: var(--muted); font-size: 13px;
    display: flex; align-items: center; gap: 14px;
  }
  #lightbox .lb-nav {
    position: absolute; top: 50%; transform: translateY(-50%);
    background: rgba(30,36,48,.85); border: 1px solid var(--line);
    color: var(--text); width: 40px; height: 40px; border-radius: 50%;
    cursor: pointer; font-size: 20px; line-height: 1;
  }
  #lightbox .lb-nav:hover { border-color: var(--accent); color: var(--accent); }
  #lightbox .lb-prev { left: 16px; }
  #lightbox .lb-next { right: 16px; }
  #lightbox .lb-close {
    position: absolute; top: 14px; right: 18px;
    background: transparent; border: none; color: var(--muted);
    font-size: 28px; cursor: pointer; line-height: 1;
  }
  #lightbox .lb-close:hover { color: var(--text); }
  .bar-row { display: flex; align-items: center; gap: 8px; margin: 5px 0; }
  .bar-row code { width: 42px; text-align: right; color: var(--muted); font-size: 11px; }
  .bar {
    flex: 1; height: 16px; display: flex; overflow: hidden;
    border-radius: 3px; background: #0a0c10;
  }
  .bar > i { display: block; height: 100%; }
  .legend { margin-bottom: 8px; font-size: 12px; color: var(--muted); }
  .legend span { margin-right: 12px; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }
  iframe.viewer {
    width: 100%; height: 540px; border: 1px solid var(--line);
    border-radius: 8px; background: #000;
  }
  details { margin-top: 12px; }
  details summary { cursor: pointer; color: var(--muted); margin-bottom: 8px; }
  pre {
    background: #0a0c10; border: 1px solid var(--line); border-radius: 8px;
    padding: 12px; overflow: auto; max-height: 320px; font-size: 12px;
    color: #c9d1d9; white-space: pre-wrap;
  }
  a { color: var(--accent); }
  .run .size {
    color: #ffd166; font-weight: 600; font-variant-numeric: tabular-nums;
  }
  .disk-chip {
    margin-left: 12px; font-size: 12px; color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .disk-chip b { color: #ffd166; font-weight: 600; }
  .size-table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
  .size-table th, .size-table td { padding: 6px 8px; border-bottom: 1px solid var(--line); text-align: left; }
  .size-table th { color: var(--muted); font-weight: 500; }
  .size-table td.num, .size-table th.num { text-align: right; }
  .size-table tr.total td { border-bottom: none; font-weight: 600; color: #ffd166; padding-top: 10px; }
  .size-bar {
    height: 6px; background: #0a0c10; border-radius: 3px; overflow: hidden; margin-top: 4px;
  }
  .size-bar > i { display: block; height: 100%; background: linear-gradient(90deg, #e85d04, #ffd166); }
  .size-pills { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
  .size-pill {
    background: #0a0c10; border: 1px solid var(--line); border-radius: 999px;
    padding: 4px 10px; font-size: 11px; color: var(--muted);
  }
  .size-pill b { color: var(--text); font-weight: 600; margin-left: 4px; }
  @media (max-width: 1100px) {
    .layout { grid-template-columns: 1fr; }
    aside { max-height: 200px; }
    .grid-3, .row2 { grid-template-columns: 1fr; }
  }
  /* ---- A/B compare mode ---- */
  .cmp-pick { display: flex; align-items: center; gap: 8px; margin-bottom: 8px; }
  .cmp-tag {
    flex: none; width: 22px; height: 22px; border-radius: 50%;
    display: inline-flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 12px; color: #0b0e14;
  }
  .cmp-tag.cmp-a { background: var(--accent); }
  .cmp-tag.cmp-b { background: var(--volcano); }
  .cmp-select {
    flex: 1; min-width: 0; background: #0a0c10; color: var(--text);
    border: 1px solid var(--line); border-radius: 6px; padding: 6px 8px;
    font-size: 12px;
  }
  .cmp-go {
    width: 100%; margin-top: 4px; background: var(--accent); color: #0b0e14;
    border: none; border-radius: 6px; padding: 8px; font-weight: 600;
    cursor: pointer;
  }
  .cmp-go:hover { filter: brightness(1.1); }
  .cmp-hint { margin-top: 8px; font-size: 11px; color: var(--muted); line-height: 1.4; }
  .cmp-head {
    display: flex; flex-wrap: wrap; align-items: baseline; gap: 10px; margin-bottom: 12px;
  }
  .cmp-head h2 { margin: 0; font-size: 16px; }
  .cmp-head .swap {
    background: var(--panel); color: var(--text); border: 1px solid var(--line);
    border-radius: 6px; padding: 4px 10px; cursor: pointer; font-size: 12px;
  }
  .cmp-head .swap:hover { border-color: var(--accent); color: var(--accent); }
  .cmp-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .cmp-view { margin-bottom: 18px; }
  .cmp-view > h3 {
    margin: 0 0 8px; font-size: 12px; color: var(--muted); font-weight: 600;
    text-transform: uppercase; letter-spacing: .06em;
  }
  .cmp-cell {
    position: relative; background: var(--panel); border: 1px solid var(--line);
    border-radius: 10px; padding: 8px; cursor: zoom-in;
  }
  .cmp-cell:hover { border-color: var(--accent); }
  .cmp-cell img {
    width: 100%; height: 300px; object-fit: contain; background: #0a0c10;
    border-radius: 6px; display: block;
  }
  .cmp-cell .cmp-badge {
    position: absolute; top: 14px; left: 14px; z-index: 2;
    width: 24px; height: 24px; border-radius: 50%;
    display: inline-flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 12px; color: #0b0e14;
    box-shadow: 0 2px 8px rgba(0,0,0,.5);
  }
  .cmp-cell .cmp-badge.cmp-a { background: var(--accent); }
  .cmp-cell .cmp-badge.cmp-b { background: var(--volcano); }
  .cmp-cell .cmp-runname {
    position: absolute; bottom: 14px; left: 14px; right: 14px; z-index: 2;
    font-size: 11px; color: #dfe6f2; background: rgba(8,10,16,.72);
    border-radius: 4px; padding: 3px 8px; word-break: break-all;
    pointer-events: none;
  }
  .cmp-missing {
    height: 300px; display: flex; align-items: center; justify-content: center;
    color: var(--muted); font-size: 12px; background: #0a0c10; border-radius: 6px;
  }
  .cmp-mini {
    display: inline-flex; align-items: center; justify-content: center;
    width: 16px; height: 16px; border-radius: 50%; margin-right: 6px;
    font-weight: 700; font-size: 10px; color: #0b0e14; vertical-align: middle;
  }
  .cmp-mini.cmp-a { background: var(--accent); }
  .cmp-mini.cmp-b { background: var(--volcano); }
</style>
</head>
<body>
<header>
  <div>
    <h1>AnchorWorld Lab</h1>
    <div class="sub">观察 outputs/ · 三视图 · 权重 · 3D splat
      <span class="disk-chip" id="disk-chip"></span>
    </div>
  </div>
  <button id="mode-compare">对比模式</button>
  <button id="mode-single" style="display:none">单跑次视图</button>
  <button id="refresh">刷新列表</button>
</header>
<div class="layout">
  <aside id="runs-aside">
    <h2>
      <span>Runs</span>
      <button type="button" class="manage-toggle" id="manage-toggle" title="进入后可勾选 / 清理高斯大文件腾空间（保留 config 与截图）">整理空间</button>
    </h2>
    <div class="runs-toolbar" id="runs-toolbar">
      <button type="button" id="runs-sel-all" title="全选 / 取消全选">全选</button>
      <button type="button" id="runs-del-sel" class="danger" title="只删 ply/splat 与 win_*，保留配置和预览">清理高斯</button>
      <button type="button" id="runs-manage-done" title="退出整理">完成</button>
    </div>
    <div id="runs"></div>
    <div id="compare-bar" style="display:none">
      <h2 style="margin-top:14px">A/B 对比</h2>
      <div class="cmp-pick">
        <span class="cmp-tag cmp-a">A</span>
        <select id="cmp-a" class="cmp-select"></select>
      </div>
      <div class="cmp-pick">
        <span class="cmp-tag cmp-b">B</span>
        <select id="cmp-b" class="cmp-select"></select>
      </div>
      <button id="cmp-go" class="cmp-go">对比这两个 run</button>
      <div class="cmp-hint">在列表点选两个跑次也可快速填入 A / B</div>
    </div>
  </aside>
  <main id="main"><div class="empty">选择左侧实验跑次</div></main>
</div>
<div id="lightbox" aria-hidden="true">
  <button class="lb-close" type="button" title="关闭 (Esc)" aria-label="关闭">&times;</button>
  <button class="lb-nav lb-prev" type="button" title="上一张" aria-label="上一张">&#8249;</button>
  <img alt=""/>
  <button class="lb-nav lb-next" type="button" title="下一张" aria-label="下一张">&#8250;</button>
  <div class="lb-cap"><span id="lb-label"></span><span id="lb-hint">点击空白 / Esc 关闭 · ← → 切换</span></div>
</div>
<script>
const PALETTE = ["#e85d04","#4cc9f0","#90be6d","#f72585","#ffd166","#8338ec","#06d6a0","#118ab2"];
// NB: gaussians_scene_side_neg.png parses to view key "neg" (rsplit on "_"),
// so list both spellings to keep the opposite-side view next to "side".
const PREVIEW_ORDER = ["top","high","oblique","oblique2","low","side","neg","side_neg","front","back"];
let current = null;        // run shown in single mode
let mode = "single";       // "single" | "compare"
let managing = false;      // space-cleanup / delete UI
let lastRuns = [];         // cached run list from /api/runs
let cmpA = null, cmpB = null;
let lbItems = [];
let lbIndex = 0;
let pollTimer = null;      // progressive refresh while run is live

function setManaging(on) {
  managing = !!on;
  const aside = document.getElementById("runs-aside");
  const btn = document.getElementById("manage-toggle");
  if (aside) aside.classList.toggle("managing", managing);
  if (btn) btn.textContent = managing ? "退出整理" : "整理空间";
  if (!managing) {
    document.querySelectorAll("#runs .run-check input").forEach(b => { b.checked = false; });
  }
}

function clearPoll() {
  if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
}

function schedulePoll(progress) {
  clearPoll();
  if (mode !== "single" || !current || !progress) return;
  const ms = progress.poll_ms || (progress.running ? 3000 : null);
  if (!ms) return;
  pollTimer = setTimeout(async () => {
    if (mode !== "single" || !current) return;
    try {
      await selectRun(current, { quiet: true });
      // also refresh list badges without stealing selection
      const data = await api("/api/runs");
      const runs = Array.isArray(data) ? data : (data.runs || []);
      lastRuns = runs;
      updateDiskChip(Array.isArray(data) ? null : (data.disk || null));
      renderRunList(runs, current);
    } catch (e) {
      schedulePoll({ running: true, poll_ms: 5000 });
    }
  }, ms);
}

const lb = document.getElementById("lightbox");
const lbImg = lb.querySelector("img");
const lbLabel = document.getElementById("lb-label");

function openLightbox(items, index) {
  if (!items || !items.length) return;
  lbItems = items;
  lbIndex = ((index % items.length) + items.length) % items.length;
  const it = lbItems[lbIndex];
  lbImg.src = it.src;
  lbImg.alt = it.label || "";
  lbLabel.textContent = (it.label || "") + (items.length > 1 ? `  (${lbIndex+1}/${items.length})` : "");
  lb.classList.add("open");
  lb.setAttribute("aria-hidden", "false");
}
function closeLightbox() {
  lb.classList.remove("open");
  lb.setAttribute("aria-hidden", "true");
  lbImg.removeAttribute("src");
}
function lbStep(delta) {
  if (!lbItems.length) return;
  openLightbox(lbItems, lbIndex + delta);
}
lb.querySelector(".lb-close").onclick = (e) => { e.stopPropagation(); closeLightbox(); };
lb.querySelector(".lb-prev").onclick = (e) => { e.stopPropagation(); lbStep(-1); };
lb.querySelector(".lb-next").onclick = (e) => { e.stopPropagation(); lbStep(1); };
lb.addEventListener("click", (e) => { if (e.target === lb) closeLightbox(); });
lbImg.addEventListener("click", (e) => e.stopPropagation());
document.addEventListener("keydown", (e) => {
  if (!lb.classList.contains("open")) return;
  if (e.key === "Escape") closeLightbox();
  else if (e.key === "ArrowLeft") lbStep(-1);
  else if (e.key === "ArrowRight") lbStep(1);
});

function bindZoomables(root) {
  const imgs = [...root.querySelectorAll("img.zoomable")];
  const items = imgs.map(img => ({ src: img.currentSrc || img.src, label: img.alt || "" }));
  imgs.forEach((img, i) => {
    img.addEventListener("click", (e) => {
      e.preventDefault();
      openLightbox(items, i);
    });
  });
}

async function api(path, opts) {
  const r = await fetch(path, opts || undefined);
  if (!r.ok) {
    let msg = await r.text();
    try { msg = JSON.parse(msg).error || msg; } catch (_) {}
    throw new Error(msg || r.statusText);
  }
  const ct = r.headers.get("content-type") || "";
  if (ct.includes("application/json")) return r.json();
  return r.text();
}

function fmtTime(ts) {
  const d = new Date(ts * 1000);
  return d.toLocaleString();
}

function updateDiskChip(disk) {
  const chip = document.getElementById("disk-chip");
  if (!chip || !disk) return;
  chip.innerHTML = `· outputs <b>${disk.outputs_human}</b> / ${disk.runs} runs · disk free <b>${disk.disk_free_human}</b>`;
}

function selectedRunNames() {
  return [...document.querySelectorAll("#runs .run-check input:checked")].map(el => el.dataset.name);
}

async function deleteRuns(names) {
  if (!names || !names.length) return;
  const uniq = [...new Set(names)];
  const sizeHint = uniq.map(n => {
    const r = lastRuns.find(x => x.name === n);
    return r ? `${n} (${r.total_human || "?"})` : n;
  }).join("\n");
  const ok = confirm(
    `确认清理以下 ${uniq.length} 个跑次的高斯产物？\n` +
    `将删除 gaussians_scene.ply / .splat 与 win_* 窗目录。\n` +
    `保留 config、anchors、previews*、debug、cache、日志，便于对照与复现。\n\n${sizeHint}`
  );
  if (!ok) return;
  try {
    const data = await api("/api/runs/delete", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({names: uniq}),
    });
    if (data.errors && data.errors.length) {
      alert("部分清理失败:\n" + data.errors.map(e => `${e.name}: ${e.error}`).join("\n"));
    }
    const freed = data.freed_human || "?";
    if (data.disk) updateDiskChip(data.disk);
    const remaining = (data.runs || []).map(r => r.name);
    if (mode === "compare") {
      await loadRuns();
      if (cmpA && cmpB && remaining.includes(cmpA) && remaining.includes(cmpB)) runCompare();
      else document.getElementById("main").innerHTML =
        `<div class="empty">已清理 ${uniq.length} 个跑次的高斯产物，释放 ${freed}。配置与截图仍在，请重新选择 A/B</div>`;
    } else {
      const next = current && remaining.includes(current) ? current : (remaining[0] || null);
      await loadRuns(next);
      if (!next) document.getElementById("main").innerHTML =
        `<div class="empty">已清理高斯产物，释放 ${freed}。outputs/ 下暂无跑次</div>`;
    }
  } catch (err) {
    alert("清理失败: " + (err && err.message ? err.message : err));
  }
}

async function loadRuns(selectName) {
  const data = await api("/api/runs");
  const runs = Array.isArray(data) ? data : (data.runs || []);
  lastRuns = runs;
  updateDiskChip(Array.isArray(data) ? null : (data.disk || null));
  const box = document.getElementById("runs");
  if (!runs.length) {
    box.innerHTML = "<div class='empty'>outputs/ 下还没有跑次</div>";
    populateCompareSelects([]);
    return;
  }
  const activeName = mode === "compare" ? null : current;
  renderRunList(runs, activeName);
  populateCompareSelects(runs);
  const pick = selectName || current || runs[0].name;
  if (mode === "single" && pick) selectRun(pick);
}

function renderRunList(runs, activeName) {
  const box = document.getElementById("runs");
  if (!box) return;
  box.innerHTML = runs.map(r => {
    const bits = [];
    if (r.ply_human) bits.push(`ply ${r.ply_human}`);
    if (r.splat_human) bits.push(`splat ${r.splat_human}`);
    if (r.cache_human) bits.push(`cache ${r.cache_human}`);
    const isA = r.name===cmpA, isB = r.name===cmpB;
    let tag = "";
    if (mode === "compare" && (isA || isB)) {
      tag = `<span class="cmp-mini ${isA?'cmp-a':'cmp-b'}">${isA?'A':'B'}</span>`;
    }
    const dec = r.decode_mode || "—";
    const decCls = r.decode_mode ? `decode-${String(r.decode_mode).replace(/[^a-z0-9_]/gi,"_")}` : "decode-unknown";
    const fus = r.cond_fusion || "blend";
    const fusLabel = r.cond_fusion_label || fus;
    const fusCls = `fusion-${String(fus).replace(/[^a-z0-9_]/gi,"_")}`;
    const st = r.status || "done";
    const stLabel = r.status_label || st;
    let prog = "";
    if (r.running && r.progress_pct != null) prog = ` · ${Number(r.progress_pct).toFixed(0)}%`;
    else if (r.running && r.progress_stage) prog = ` · ${r.progress_stage}`;
    return `
    <div class="run-row ${r.name===activeName?'active':''}" data-name="${r.name}">
      <label class="run-check" title="勾选以便批量清理高斯" onclick="event.stopPropagation()">
        <input type="checkbox" data-name="${r.name}"/>
      </label>
      <button type="button" class="run" data-name="${r.name}">
        <div class="name">${tag}${r.name}</div>
        <div class="meta"><span class="size">${r.total_human || (r.size_mb + ' MB')}</span> · ${fmtTime(r.mtime)}</div>
        <div>
          <span class="status-badge status-${escapeHtml(st)}">${escapeHtml(stLabel)}${escapeHtml(prog)}</span>
          <span class="fusion-badge ${fusCls}" title="条件融合方法">${escapeHtml(fusLabel)} · ${escapeHtml(fus)}</span>
          <span class="decode-badge ${decCls}" title="SLAT decode">decode · ${escapeHtml(dec)}</span>
        </div>
        <div class="meta">${bits.join(' · ') || (r.has_previews?'previews': (r.running ? '采样中…' : ''))}</div>
      </button>
      <button type="button" class="run-del" data-name="${r.name}" title="清理此跑次的高斯产物（保留配置与截图）">×</button>
    </div>`;
  }).join("");
  box.querySelectorAll(".run").forEach(btn => {
    btn.onclick = () => {
      if (mode === "compare") pickForCompare(btn.dataset.name);
      else selectRun(btn.dataset.name);
    };
  });
  box.querySelectorAll(".run-del").forEach(btn => {
    btn.onclick = (e) => {
      e.stopPropagation();
      deleteRuns([btn.dataset.name]);
    };
  });
}

function populateCompareSelects(runs) {
  const opts = runs.map(r => `<option value="${r.name}">${r.name}</option>`).join("");
  const selA = document.getElementById("cmp-a");
  const selB = document.getElementById("cmp-b");
  if (selA) { selA.innerHTML = `<option value="">— 选 run A —</option>` + opts; selA.value = cmpA || ""; }
  if (selB) { selB.innerHTML = `<option value="">— 选 run B —</option>` + opts; selB.value = cmpB || ""; }
}

// Clicking runs in the sidebar while in compare mode: first pick -> A, second
// (distinct) pick -> B and compare; further picks replace B. Clicking the run
// already assigned to A is ignored (use the dropdowns / swap to rearrange).
function pickForCompare(name) {
  if (!cmpA) cmpA = name;
  else if (name !== cmpA) cmpB = name;
  loadRuns().then(() => { if (cmpA && cmpB) runCompare(); });
}

async function runCompare() {
  if (!cmpA || !cmpB) {
    document.getElementById("main").innerHTML =
      `<div class="empty">请选择两个 run 进行对比（A 与 B）</div>`;
    return;
  }
  if (cmpA === cmpB) {
    document.getElementById("main").innerHTML =
      `<div class="empty">A 和 B 是同一个跑次，请选两个不同的 run</div>`;
    return;
  }
  const [a, b] = await Promise.all([
    api("/api/run/" + encodeURIComponent(cmpA)),
    api("/api/run/" + encodeURIComponent(cmpB)),
  ]);
  renderCompare(a, b);
}

function cmpCell(side, runName, url, viewLabel) {
  if (!url) {
    return `<div class="cmp-cell"><div class="cmp-missing">${escapeHtml(runName)} 无 ${viewLabel} 视角</div></div>`;
  }
  return `
    <div class="cmp-cell">
      <span class="cmp-badge ${side==='A'?'cmp-a':'cmp-b'}">${side}</span>
      <span class="cmp-runname">${escapeHtml(runName)}</span>
      <img class="cmp-img" src="${url}" alt="${side} ${viewLabel}" data-side="${side}" data-view="${viewLabel}" title="点击放大 / A·B 切换"/>
    </div>`;
}

function renderCompare(a, b) {
  const pa = a.previews || {}, pb = b.previews || {};
  const sa = a.previews_ss || {}, sb = b.previews_ss || {};
  const views = [];
  for (const v of PREVIEW_ORDER) if (pa[v] || pb[v]) views.push(v);
  for (const v of Object.keys(pa)) if (!views.includes(v)) views.push(v);
  for (const v of Object.keys(pb)) if (!views.includes(v)) views.push(v);

  const ssViews = [];
  for (const v of PREVIEW_ORDER) if (sa[v] || sb[v]) ssViews.push(v);
  for (const v of Object.keys(sa)) if (!ssViews.includes(v)) ssViews.push(v);
  for (const v of Object.keys(sb)) if (!ssViews.includes(v)) ssViews.push(v);

  const mkBlocks = (viewList, srcA, srcB, prefix) => viewList.map(v => {
    const label = prefix ? `${prefix} · ${v}` : v;
    const cells = cmpCell("A", a.name, srcA[v], label) + cmpCell("B", b.name, srcB[v], label);
    return `
      <div class="cmp-view" data-view="${label}">
        <h3>${label}</h3>
        <div class="cmp-grid">${cells}</div>
      </div>`;
  }).join("");

  const ssBlocks = ssViews.length
    ? `<div class="section-label">SS 体素白膜</div>${mkBlocks(ssViews, sa, sb, "ss")}`
    : "";
  const gsBlocks = views.length
    ? `<div class="section-label">Gaussian 彩色</div>${mkBlocks(views, pa, pb, "")}`
    : "";

  const detailBy = (run) => {
    const map = {};
    (run.previews_detail || []).forEach(r => { map[r.id] = r; });
    return map;
  };
  const da = detailBy(a), db = detailBy(b);
  const detailIds = [];
  (a.previews_detail || []).forEach(r => { if (!detailIds.includes(r.id)) detailIds.push(r.id); });
  (b.previews_detail || []).forEach(r => { if (!detailIds.includes(r.id)) detailIds.push(r.id); });
  const detailBlocks = detailIds.map(id => {
    const ra = da[id] || {}, rb = db[id] || {};
    const label = ra.label || rb.label || id;
    return ["top", "oblique"].map(view => {
      const viewLabel = view === "top" ? "俯视" : "斜视";
      const title = `${label} · ${viewLabel}`;
      const cells = cmpCell("A", a.name, ra[view], title) + cmpCell("B", b.name, rb[view], title);
      return `<div class="cmp-view" data-view="${escapeHtml(title)}"><h3>${escapeHtml(title)}</h3><div class="cmp-grid">${cells}</div></div>`;
    }).join("");
  }).join("");
  const detailSection = detailBlocks
    ? `<div class="section-label">近景</div>${detailBlocks}`
    : "";

  document.getElementById("main").innerHTML = `
    <div class="cmp-head">
      <h2>A/B 对比</h2>
      <span class="cmp-tag cmp-a">A</span><strong>${escapeHtml(a.name)}</strong>
      <span style="color:var(--muted)">vs</span>
      <span class="cmp-tag cmp-b">B</span><strong>${escapeHtml(b.name)}</strong>
      <button class="swap" id="cmp-swap" type="button">⇄ 交换 A/B</button>
    </div>
    ${ssBlocks}${gsBlocks}${detailSection || (!ssBlocks && !gsBlocks ? "<div class='empty'>两个跑次都没有预览图</div>" : "")}
  `;

  // Lightbox: for each view collect A then B, so ←/→ steps across views & sides.
  const items = [];
  ssViews.forEach(v => {
    if (sa[v]) items.push({ src: sa[v], label: `A · ${a.name} · ss · ${v}` });
    if (sb[v]) items.push({ src: sb[v], label: `B · ${b.name} · ss · ${v}` });
  });
  views.forEach(v => {
    if (pa[v]) items.push({ src: pa[v], label: `A · ${a.name} · ${v}` });
    if (pb[v]) items.push({ src: pb[v], label: `B · ${b.name} · ${v}` });
  });
  detailIds.forEach(id => {
    const ra = da[id] || {}, rb = db[id] || {};
    const label = ra.label || rb.label || id;
    ["top", "oblique"].forEach(view => {
      const viewLabel = view === "top" ? "俯视" : "斜视";
      if (ra[view]) items.push({ src: ra[view], label: `A · ${a.name} · ${label} · ${viewLabel}` });
      if (rb[view]) items.push({ src: rb[view], label: `B · ${b.name} · ${label} · ${viewLabel}` });
    });
  });
  document.querySelectorAll(".cmp-img").forEach(img => {
    img.addEventListener("click", (e) => {
      e.preventDefault();
      const side = img.dataset.side, view = img.dataset.view;
      let idx = items.findIndex(it =>
        (side === "A" ? it.label.startsWith("A ·") : it.label.startsWith("B ·")) &&
        it.label.endsWith("· " + view));
      if (idx < 0) idx = 0;
      openLightbox(items, idx);
    });
  });
  document.getElementById("cmp-swap").onclick = () => {
    [cmpA, cmpB] = [cmpB, cmpA];
    runCompare();
  };
}

function setMode(next) {
  mode = next;
  document.getElementById("compare-bar").style.display = mode === "compare" ? "block" : "none";
  document.getElementById("mode-compare").style.display = mode === "compare" ? "none" : "";
  document.getElementById("mode-single").style.display = mode === "compare" ? "" : "none";
  if (mode === "compare") {
    if (!cmpA && lastRuns[0]) cmpA = lastRuns[0].name;
    if (!cmpB && lastRuns[1]) cmpB = lastRuns[1].name;
    loadRuns().then(runCompare);
  } else {
    loadRuns();
  }
}

function sizePanel(sizes) {
  if (!sizes) return "<div class='empty'>无体积信息</div>";
  const rows = (sizes.parts || []).map(p => `
    <tr>
      <td>${escapeHtml(p.label)}</td>
      <td class="num">${escapeHtml(p.human)}</td>
      <td class="num">${p.pct}%</td>
    </tr>
    <tr><td colspan="3" style="padding:0 8px 8px">
      <div class="size-bar"><i style="width:${Math.max(p.pct, 0.5)}%"></i></div>
    </td></tr>`).join("");
  return `
    <div style="margin-bottom:6px;color:var(--muted);font-size:12px">本跑次目录占用</div>
    <table class="size-table">
      <thead><tr><th>产物</th><th class="num">大小</th><th class="num">占比</th></tr></thead>
      <tbody>${rows}
        <tr class="total"><td>合计</td><td class="num">${escapeHtml(sizes.total_human)}</td><td class="num">100%</td></tr>
      </tbody>
    </table>`;
}

function weightBars(plan) {
  if (!plan || !plan.window_center_weights) return "<div class='empty'>无权重数据</div>";
  const keys = [];
  for (const w of plan.window_center_weights) {
    for (const k of Object.keys(w.weights || {})) if (!keys.includes(k)) keys.push(k);
  }
  const color = Object.fromEntries(keys.map((k,i)=>[k, PALETTE[i%PALETTE.length]]));
  const legend = keys.map(k => `<span><i class="dot" style="background:${color[k]}"></i>${k}</span>`).join("");
  const rows = plan.window_center_weights.map(w => {
    const gi = w.grid_index || [];
    const label = gi.length >= 3 ? `${gi[0]},${gi[2]}` : String(gi);
    const segs = keys.map(k => {
      const v = +(w.weights?.[k] || 0);
      if (v < 1e-4) return "";
      return `<i title="${k}=${v.toFixed(3)}" style="width:${(v*100).toFixed(2)}%;background:${color[k]}"></i>`;
    }).join("");
    return `<div class="bar-row"><code>${label}</code><div class="bar">${segs}</div></div>`;
  }).join("");
  return `<div class="legend">${legend}</div>${rows}`;
}

function progressPanel(p) {
  if (!p) return "";
  const pct = p.pct != null ? Number(p.pct) : null;
  const indeterminate = p.running && pct == null;
  const width = pct != null ? Math.max(2, Math.min(100, pct)) : 30;
  const winBit = (p.windows_total != null)
    ? ` · windows ${p.windows_done || 0}/${p.windows_total}`
    : "";
  const stepBit = p.step ? ` · ${escapeHtml(p.step)}` : "";
  const logBit = p.log_name ? ` · log ${escapeHtml(p.log_name)}` : "";
  const auto = p.running ? " · 自动刷新中" : "";
  return `
    <div class="progress-card">
      <div class="prog-head">
        <span class="status-badge status-${escapeHtml(p.status || "")}">${escapeHtml(p.status_label || "")}</span>
        <strong>${escapeHtml(p.stage_label || "")}</strong>
        <span class="prog-meta">${pct != null ? pct.toFixed(0) + "%" : ""}${stepBit}${winBit}${logBit}${auto}</span>
      </div>
      <div class="progress-track ${indeterminate ? "indeterminate" : ""}"><i style="width:${width}%"></i></div>
      <div class="prog-meta" style="margin-top:8px">${escapeHtml(p.detail || (p.running ? "采样进行中，预览会在 decode 后出现…" : ""))}</div>
    </div>`;
}

function windowsPanel(wins) {
  if (!wins || !wins.length) {
    return `<div class="empty">尚无 win_*（decode 阶段才会逐窗写出 mesh.ply）</div>`;
  }
  const ready = wins.filter(w => w.has_mesh).length;
  const chips = wins.map(w => `
    <div class="win-chip ${w.has_mesh ? "ready" : ""}">
      <span class="tag">${escapeHtml(w.tag)}</span>
      ${w.has_mesh
        ? `mesh ${escapeHtml(w.mesh_human || "")}${w.num_gaussians != null ? `<br/>n=${w.num_gaussians}` : ""}`
        : "等待解码"}
    </div>`).join("");
  return `<div class="prog-meta" style="margin-bottom:6px">已写出 ${ready}/${wins.length} 窗</div><div class="win-grid">${chips}</div>`;
}

async function selectRun(name, opts) {
  const quiet = !!(opts && opts.quiet);
  current = name;
  document.querySelectorAll(".run-row").forEach(b => b.classList.toggle("active", b.dataset.name===name));
  const d = await api("/api/run/" + encodeURIComponent(name));
  if (d.error) {
    document.getElementById("main").innerHTML = `<div class="empty">${d.error}</div>`;
    clearPoll();
    return;
  }

  const pv = d.previews || {};
  const pvSs = d.previews_ss || {};
  const img = (url, label) => `
    <div class="card"><h3>${label}</h3>
      ${url ? `<img class="zoomable" src="${url}" alt="${label}" title="点击放大"/>` : `<div class="empty">无预览</div>`}
    </div>`;

  const previewOrder = ["top","high","oblique","oblique2","low","side","side_neg","front","back"];
  const sortViews = (keys) => {
    const ks = [...keys];
    ks.sort((a, b) => {
      const ia = previewOrder.indexOf(a), ib = previewOrder.indexOf(b);
      if (ia === -1 && ib === -1) return a.localeCompare(b);
      if (ia === -1) return 1;
      if (ib === -1) return -1;
      return ia - ib;
    });
    return ks;
  };

  const previewKeys = sortViews(Object.keys(pv));
  const ssKeys = sortViews(Object.keys(pvSs));
  const pairViews = [];
  for (const v of ["top", "oblique", "side", "high", "oblique2", "low", "side_neg", "front", "back"]) {
    if (pvSs[v] || pv[v]) pairViews.push(v);
  }
  for (const v of previewKeys) if (!pairViews.includes(v)) pairViews.push(v);
  for (const v of ssKeys) if (!pairViews.includes(v)) pairViews.push(v);

  let pairBlock;
  if (pairViews.length && (ssKeys.length || previewKeys.length)) {
    const rows = pairViews.map(v => {
      const left = pvSs[v]
        ? `<div class="pair-cell"><div class="pair-tag">SS 白膜 · ${v}</div><img class="zoomable" src="${pvSs[v]}" alt="ss ${v}" title="点击放大"/></div>`
        : `<div class="pair-cell"><div class="pair-tag">SS 白膜 · ${v}</div><div class="empty">无</div></div>`;
      const right = pv[v]
        ? `<div class="pair-cell"><div class="pair-tag">彩色 · ${v}</div><img class="zoomable" src="${pv[v]}" alt="${v}" title="点击放大"/></div>`
        : `<div class="pair-cell"><div class="pair-tag">彩色 · ${v}</div><div class="empty">无</div></div>`;
      return `<div class="pair-row"><h3>${v}</h3><div class="pair-grid">${left}${right}</div></div>`;
    }).join("");
    const ssBtn = (!ssKeys.length && d.has_ss_coords)
      ? `<button type="button" id="btn-ss-render" style="margin-left:8px">生成 SS 白膜</button>`
      : (ssKeys.length ? `<button type="button" id="btn-ss-render" style="margin-left:8px">重渲 SS 白膜</button>` : "");
    const needOblique = d.files && d.files.ply && !pv.oblique;
    const gsBtn = (d.files && d.files.ply)
      ? `<button type="button" id="btn-gs-render" style="margin-left:8px">${needOblique ? "补渲斜视 oblique" : "重渲彩色预览"}</button>`
      : "";
    pairBlock = `
      <div class="section-label" style="margin-top:14px">同视角对照 <span style="color:var(--muted);font-weight:400">左=SS一阶段白膜 · 右=Gaussian彩色（同一相机）</span>${ssBtn}${gsBtn}</div>
      <div class="hint-box">左右同角度。左边碎/断 → 体素问题；左边成形右边糊 → 纹理/SLAT。缺 oblique 时点「补渲斜视」。</div>
      ${rows}`;
  } else if (d.has_ss_coords || (d.files && d.files.ply)) {
    const ssBtn = d.has_ss_coords
      ? `<button type="button" id="btn-ss-render" style="margin-top:10px;margin-right:8px">生成 SS 白膜</button>`
      : "";
    const gsBtn = (d.files && d.files.ply)
      ? `<button type="button" id="btn-gs-render" style="margin-top:10px">渲彩色预览 (top/oblique/side)</button>`
      : "";
    pairBlock = `
      <div class="card" style="margin-top:12px">
        <h3>同视角对照</h3>
        <div class="empty">尚无预览</div>
        ${ssBtn}${gsBtn}
      </div>`;
  } else {
    pairBlock = `
      <div class="card" style="margin-top:12px">
        <h3>同视角对照</h3>
        <div class="empty">${d.progress && d.progress.running ? "进行中…" : "无 cache/world_coords.pt 或彩色预览"}</div>
      </div>`;
  }

  // Extra previews* groups (previews_ringfix / previews_hi / ...) shown generically
  const extraGroups = d.preview_groups || {};
  let extraBlock = "";
  const groupNames = Object.keys(extraGroups).sort();
  if (groupNames.length) {
    extraBlock = groupNames.map(g => {
      const views = sortViews(Object.keys(extraGroups[g]));
      return `<div class="section-label" style="margin-top:18px">${escapeHtml(g)}
        <span style="color:var(--muted);font-weight:400">${views.length} 视角</span></div>
        <div class="grid-previews">${views.map(v => `
          <div class="card"><h3>${escapeHtml(g)} · ${v}</h3>
            <img class="zoomable" src="${extraGroups[g][v]}" alt="${escapeHtml(g)} ${v}" title="点击放大"/>
          </div>`).join("")}</div>`;
    }).join("");
  }

  // Anchor red-box overlays (separate from plain previews)
  const pvAnc = d.previews_anchors || {};
  const ancKeys = sortViews(Object.keys(pvAnc));
  const wantAncViews = ["top", "oblique", "side"].filter(v => true);
  let anchorBoxBlock = "";
  if (d.has_anchor_cfg && d.files && d.files.ply) {
    const shown = wantAncViews.filter(v => pvAnc[v]);
    const missing = wantAncViews.filter(v => !pvAnc[v]);
    const btnLabel = shown.length ? "重渲锚点红框" : "生成锚点红框 (top/oblique/side)";
    const grid = shown.length
      ? `<div class="grid-previews">${shown.map(v => `
          <div class="card"><h3>锚点框 · ${v}</h3>
            <img class="zoomable" src="${pvAnc[v]}" alt="anchor ${v}" title="点击放大"/>
          </div>`).join("")}</div>`
      : `<div class="empty">尚无锚点红框图${missing.length ? "（缺 " + missing.join(", ") + "）" : ""}</div>`;
    anchorBoxBlock = `
      <div class="section-label" style="margin-top:18px">锚点位置（红框）
        <span style="color:var(--muted);font-weight:400">只标 config 里的 anchor 窗；原 top/side/oblique 无框图仍在上方</span>
        <button type="button" id="btn-anchor-boxes" style="margin-left:8px">${btnLabel}</button>
      </div>
      <div class="hint-box">红框 = 该锚点所在板（grid 位置）。四角 + 中间锚都会标出。</div>
      ${grid}`;
  }

  const detailList = d.previews_detail || [];
  let detailBlock = "";
  if (d.files && d.files.ply) {
    const detailBtn = `<button type="button" id="btn-detail-render" style="margin-left:8px">${detailList.length ? "重渲近景" : "生成近景"}</button>`;
    const detailRows = detailList.map(r => {
      const cell = (url, tag) => url
        ? `<div class="pair-cell"><div class="pair-tag">${tag}</div><img class="zoomable" src="${url}" alt="${escapeHtml(r.label)} ${tag}" title="点击放大"/></div>`
        : `<div class="pair-cell"><div class="pair-tag">${tag}</div><div class="empty">无</div></div>`;
      return `<div class="pair-row"><h3>${escapeHtml(r.label)}</h3><div class="pair-grid">${cell(r.top, "俯视")}${cell(r.oblique, "斜视")}</div></div>`;
    }).join("");
    const indexCard = d.previews_detail_index
      ? `<div class="card" style="max-width:480px;margin-bottom:12px"><h3>取景位置</h3><img class="zoomable" src="${d.previews_detail_index}" alt="取景位置" title="点击放大"/></div>`
      : "";
    detailBlock = `
      <div class="section-label" style="margin-top:18px">近景
        <span style="color:var(--muted);font-weight:400">约 3×，俯视与斜视同一取景</span>
        ${detailBtn}
      </div>
      <div class="hint-box">看建筑块、交界和地表纹理。整图仍在上面。</div>
      ${indexCard}
      ${detailRows || `<div class="empty">尚无近景</div>`}`;
  }

  const anchors = (d.anchors||[]).map(a => `
    <figure><img class="zoomable" src="${a.url}" alt="${a.id}" title="点击放大"/><figcaption>${a.id}</figcaption></figure>`).join("")
    || "<div class='empty'>无锚点图</div>";

  const viewer = d.viewer_url
    ? `<iframe class="viewer" src="${d.viewer_url}" allow="fullscreen"></iframe>
       <p style="margin:8px 0 0;font-size:12px;color:var(--muted)">
         <a href="${d.viewer_url}" target="_blank">新窗口打开 3D viewer</a>
         · WASD 移动 · 鼠标拖拽视角 · 滚轮缩放
       </p>`
    : `<div class="empty">${
        d.progress && d.progress.gaussian_purged
          ? "已清高斯：ply/splat 已删，config 与预览仍在（可复现）"
          : (d.progress && d.progress.running ? "进行中：ply/splat 尚未写出" : "无 .splat / .ply")
      }</div>`;

  const cfg = d.config ? JSON.stringify(d.config, null, 2) : "(no config)";
  const planInfo = d.plan
    ? `world ${JSON.stringify(d.plan.world_size)} · windows ${d.plan.num_windows}`
    : "";
  const sizeInfo = d.sizes ? d.sizes.total_human : "";
  const pills = [];
  if (d.progress && d.progress.status) {
    pills.push(`<span class="status-badge status-${escapeHtml(d.progress.status)}">${escapeHtml(d.progress.status_label || d.progress.status)}</span>`);
  }
  if (d.cond_fusion) {
    const fusCls = `fusion-${String(d.cond_fusion).replace(/[^a-z0-9_]/gi,"_")}`;
    const fusLabel = d.cond_fusion_label || d.cond_fusion;
    pills.push(`<span class="fusion-badge ${fusCls}" title="source: ${escapeHtml(d.cond_fusion_source || '')}">${escapeHtml(fusLabel)} · ${escapeHtml(d.cond_fusion)}</span>`);
  }
  if (d.decode_mode) {
    const decCls = `decode-${String(d.decode_mode).replace(/[^a-z0-9_]/gi,"_")}`;
    pills.push(`<span class="decode-badge ${decCls}" title="source: ${escapeHtml(d.decode_mode_source || '')}">decode · ${escapeHtml(d.decode_mode)}</span>`);
  }
  if (d.files?.ply) pills.push(`<span class="size-pill">ply<b>${escapeHtml((d.sizes?.parts||[]).find(p=>p.label.includes('.ply'))?.human || '')}</b></span>`);
  if (d.files?.splat) pills.push(`<span class="size-pill">splat<b>${escapeHtml((d.sizes?.parts||[]).find(p=>p.label.includes('.splat'))?.human || '')}</b></span>`);
  const cachePart = (d.sizes?.parts||[]).find(p => p.label.startsWith("cache"));
  if (cachePart) pills.push(`<span class="size-pill">cache<b>${escapeHtml(cachePart.human)}</b></span>`);

  const logTitle = d.log_file ? `日志 ${d.log_file} (tail)` : "日志 (tail)";

  document.getElementById("main").innerHTML = `
    <div style="margin-bottom:10px;display:flex;flex-wrap:wrap;align-items:baseline;gap:8px">
      <strong style="font-size:16px">${d.name}</strong>
      <span style="color:var(--muted);font-size:12px">${planInfo}</span>
      <span class="size-pill" style="margin-left:auto">目录合计 <b>${escapeHtml(sizeInfo)}</b></span>
    </div>
    <div class="size-pills">${pills.join("")}</div>
    ${progressPanel(d.progress)}
    ${pairBlock}
    ${extraBlock}
    ${anchorBoxBlock}
    ${detailBlock}
    <div class="row2">
      <div class="card">
        <h3>Anchors</h3>
        <div class="anchors">${anchors}</div>
        <h3 style="margin-top:14px">Windows</h3>
        ${windowsPanel(d.windows)}
        <h3 style="margin-top:14px">Window weights</h3>
        ${weightBars(d.plan)}
        <h3 style="margin-top:14px">Disk usage</h3>
        ${sizePanel(d.sizes)}
      </div>
      <div class="card">
        <h3>3D Viewer</h3>
        ${viewer}
      </div>
    </div>
    <details>
      <summary>Config</summary>
      <pre>${escapeHtml(cfg)}</pre>
    </details>
    <details open>
      <summary>${escapeHtml(logTitle)}</summary>
      <pre>${escapeHtml(d.log_tail || "(no log yet)")}</pre>
    </details>
  `;
  bindZoomables(document.getElementById("main"));
  const btnSs = document.getElementById("btn-ss-render");
  if (btnSs) {
    btnSs.onclick = async () => {
      btnSs.disabled = true;
      btnSs.textContent = "渲染中…";
      try {
        const r = await api("/api/run/" + encodeURIComponent(name) + "/render_ss", {
          method: "POST",
          body: JSON.stringify({
            views: "top,high,oblique,oblique2,low,side,side_neg,front,back",
            res: 800,
          }),
        });
        if (!r.ok) {
          alert(r.error || "渲染失败");
          btnSs.disabled = false;
          btnSs.textContent = "生成 SS 白膜";
          return;
        }
        await selectRun(name, { quiet: true });
      } catch (e) {
        alert(String(e));
        btnSs.disabled = false;
        btnSs.textContent = "生成 SS 白膜";
      }
    };
  }
  const btnGs = document.getElementById("btn-gs-render");
  if (btnGs) {
    btnGs.onclick = async () => {
      btnGs.disabled = true;
      const prevLabel = btnGs.textContent;
      btnGs.textContent = "渲染中…";
      try {
        const r = await api("/api/run/" + encodeURIComponent(name) + "/render_previews", {
          method: "POST",
          body: JSON.stringify({
            views: "top,oblique,side",
            res: 800,
            world_y_up: true,
          }),
        });
        if (!r.ok) {
          alert(r.error || "渲染失败");
          btnGs.disabled = false;
          btnGs.textContent = prevLabel;
          return;
        }
        await selectRun(name, { quiet: true });
      } catch (e) {
        alert(String(e));
        btnGs.disabled = false;
        btnGs.textContent = prevLabel;
      }
    };
  }
  const btnDetail = document.getElementById("btn-detail-render");
  if (btnDetail) {
    btnDetail.onclick = async () => {
      btnDetail.disabled = true;
      const prevLabel = btnDetail.textContent;
      btnDetail.textContent = "渲染中…";
      try {
        const r = await api("/api/run/" + encodeURIComponent(name) + "/render_details", {
          method: "POST",
          body: JSON.stringify({}),
        });
        if (!r.ok) {
          alert(r.error || "渲染失败");
          btnDetail.disabled = false;
          btnDetail.textContent = prevLabel;
          return;
        }
        await selectRun(name, { quiet: true });
      } catch (e) {
        alert(String(e));
        btnDetail.disabled = false;
        btnDetail.textContent = prevLabel;
      }
    };
  }
  const btnAnc = document.getElementById("btn-anchor-boxes");
  if (btnAnc) {
    btnAnc.onclick = async () => {
      btnAnc.disabled = true;
      const prevLabel = btnAnc.textContent;
      btnAnc.textContent = "渲染中…";
      try {
        const r = await api("/api/run/" + encodeURIComponent(name) + "/render_anchor_boxes", {
          method: "POST",
          body: JSON.stringify({ views: "top,oblique,side", res: 800, world_y_up: true }),
        });
        if (!r.ok) {
          alert(r.error || "渲染失败");
          btnAnc.disabled = false;
          btnAnc.textContent = prevLabel;
          return;
        }
        await selectRun(name, { quiet: true });
      } catch (e) {
        alert(String(e));
        btnAnc.disabled = false;
        btnAnc.textContent = prevLabel;
      }
    };
  }
  schedulePoll(d.progress);
  if (!quiet) {
    // keep sidebar highlight in sync
    document.querySelectorAll(".run-row").forEach(b => b.classList.toggle("active", b.dataset.name===name));
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
}

document.getElementById("refresh").onclick = () => loadRuns(current);
document.getElementById("mode-compare").onclick = () => setMode("compare");
document.getElementById("mode-single").onclick = () => setMode("single");
document.getElementById("cmp-go").onclick = () => {
  cmpA = document.getElementById("cmp-a").value || null;
  cmpB = document.getElementById("cmp-b").value || null;
  loadRuns().then(runCompare);
};
document.getElementById("manage-toggle").onclick = () => setManaging(!managing);
document.getElementById("runs-manage-done").onclick = () => setManaging(false);
document.getElementById("runs-sel-all").onclick = () => {
  const boxes = [...document.querySelectorAll("#runs .run-check input")];
  if (!boxes.length) return;
  const allOn = boxes.every(b => b.checked);
  boxes.forEach(b => { b.checked = !allOn; });
};
document.getElementById("runs-del-sel").onclick = () => {
  const names = selectedRunNames();
  if (!names.length) {
    alert("请先勾选要清理高斯的跑次");
    return;
  }
  deleteRuns(names);
};
setManaging(false);
loadRuns();
</script>
</body>
</html>
"""


class LabHandler(BaseHTTPRequestHandler):
    server_version = "AnchorWorldLab/1.0"

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("[lab] " + (fmt % args) + "\n")

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: Any) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send(code, data, "application/json; charset=utf-8")

    def _send_file(self, fp: Path, content_type: str | None = None) -> None:
        ctype = content_type or mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
        # Browsers sometimes guess wrong for .splat
        if fp.suffix.lower() == ".splat":
            ctype = "application/octet-stream"
        try:
            size = fp.stat().st_size
        except OSError:
            self._send(404, b"not found", "text/plain")
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        try:
            with open(fp, "rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except BrokenPipeError:
            pass

    def _send_splat_decimated(self, fp: Path, max_points: int) -> None:
        """Stream a .splat keeping only ceil(total/stride) rows (stride decimation).

        Mirrors the client's ``for i in range(0, total, stride)`` selection so a
        12M-point, 390 MB splat is served as ~400 K rows (~13 MB). 1 MB read
        blocks are exact multiples of the 32-byte row (32 768 rows), so no
        cross-boundary handling is needed and the full file never sits in RAM.
        """
        row = 32
        try:
            size = fp.stat().st_size
        except OSError:
            self._send(404, b"not found", "text/plain")
            return
        total = size // row
        mp = max(1, int(max_points))
        stride = math.ceil(total / mp) if total > mp else 1
        n_out = math.ceil(total / stride)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(n_out * row))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        try:
            base = 0
            with open(fp, "rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    if stride > 1:
                        arr = np.frombuffer(chunk, dtype=np.uint8).reshape(-1, row)
                        gidx = base + np.arange(arr.shape[0])
                        keep = (gidx % stride) == 0
                        if bool(keep.any()):
                            self.wfile.write(arr[keep].tobytes())
                    else:
                        self.wfile.write(chunk)
                    base += len(chunk) // row
        except BrokenPipeError:
            pass

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html", "/lab", "/lab/"):
            self._send(200, LAB_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return

        if path == "/api/runs":
            runs = _list_runs()
            self._json(200, {"runs": runs, "disk": _outputs_disk_summary(runs)})
            return

        m = re.match(r"^/api/run/([^/]+)$", path)
        if m:
            name = urllib.parse.unquote(m.group(1))
            detail = _run_detail(name)
            # viewer_url is already same-origin relative (/viewer/...?asset=/files/...)
            self._json(200, detail)
            return

        # Serve embedded splat viewer (same origin as Lab)
        if path == "/viewer" or path == "/viewer/":
            path = "/viewer/index.html"
        if path.startswith("/viewer/"):
            rel = path[len("/viewer/") :]
            if not rel or rel.endswith("/"):
                rel = (rel or "") + "index.html"
            fp = _safe_under(ROOT / "viewer", rel)
            if fp is None:
                self._send(404, b"viewer asset not found", "text/plain")
                return
            self._send_file(fp)
            return

        m = re.match(r"^/files/(.+)$", path)
        if m:
            rel = urllib.parse.unquote(m.group(1))
            fp = _safe_under(OUTPUTS, rel)
            if fp is None:
                self._send(404, b"not found", "text/plain")
                return
            qs = urllib.parse.parse_qs(parsed.query)
            mp_raw = (qs.get("max_points") or [None])[0]
            if fp.suffix.lower() == ".splat" and mp_raw:
                try:
                    self._send_splat_decimated(fp, int(mp_raw))
                except ValueError:
                    self._send_file(fp)
            else:
                self._send_file(fp)
            return

        self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._json(400, {"error": "invalid JSON body"})
            return

        if path == "/api/runs/delete":
            names = body.get("names") if isinstance(body, dict) else None
            if not isinstance(names, list) or not names:
                self._json(400, {"error": "expected {\"names\": [\"run\", ...]}"})
                return
            result = _delete_runs([str(n) for n in names])
            self._json(200 if result.get("ok") else 207, result)
            return

        m = re.match(r"^/api/run/([^/]+)/delete$", path)
        if m:
            name = urllib.parse.unquote(m.group(1))
            result = _delete_runs([name])
            self._json(200 if result.get("ok") else 404, result)
            return

        m = re.match(r"^/api/run/([^/]+)/render_ss$", path)
        if m:
            name = urllib.parse.unquote(m.group(1))
            views = "top,high,oblique,oblique2,low,side,side_neg,front,back"
            res = 800
            if isinstance(body, dict):
                if body.get("views"):
                    views = str(body["views"])
                if body.get("res"):
                    try:
                        res = int(body["res"])
                    except (TypeError, ValueError):
                        res = 800
            result = _render_ss_previews(name, views=views, res=res)
            self._json(200 if result.get("ok") else 400, result)
            return

        m = re.match(r"^/api/run/([^/]+)/render_previews$", path)
        if m:
            name = urllib.parse.unquote(m.group(1))
            views = "top,oblique,side"
            res = 800
            world_y_up = True
            if isinstance(body, dict):
                if body.get("views"):
                    views = str(body["views"])
                if body.get("res"):
                    try:
                        res = int(body["res"])
                    except (TypeError, ValueError):
                        res = 800
                if "world_y_up" in body:
                    world_y_up = bool(body["world_y_up"])
            result = _render_gs_previews(
                name, views=views, res=res, world_y_up=world_y_up
            )
            self._json(200 if result.get("ok") else 400, result)
            return

        m = re.match(r"^/api/run/([^/]+)/render_details$", path)
        if m:
            name = urllib.parse.unquote(m.group(1))
            result = _render_detail_previews(name)
            self._json(200 if result.get("ok") else 400, result)
            return

        m = re.match(r"^/api/run/([^/]+)/render_anchor_boxes$", path)
        if m:
            name = urllib.parse.unquote(m.group(1))
            views = "top,oblique,side"
            res = 800
            world_y_up = True
            if isinstance(body, dict):
                if body.get("views"):
                    views = str(body["views"])
                if body.get("res"):
                    try:
                        res = int(body["res"])
                    except (TypeError, ValueError):
                        res = 800
                if "world_y_up" in body:
                    world_y_up = bool(body["world_y_up"])
            result = _render_anchor_box_previews(
                name, views=views, res=res, world_y_up=world_y_up
            )
            self._json(200 if result.get("ok") else 400, result)
            return

        self._json(404, {"error": "not found"})

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()


def main() -> None:
    ap = argparse.ArgumentParser(description="AnchorWorld experiment lab UI")
    ap.add_argument("--port", type=int, default=7862)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--no-viewer", action="store_true", help="不要自动拉起 viewer/serve.py")
    args = ap.parse_args()

    if not args.no_viewer:
        print(f"[lab] ensuring splat viewer on :{VIEWER_PORT} ...")
        _ensure_viewer()

    httpd = ThreadingHTTPServer((args.host, args.port), LabHandler)
    print(f"[lab] AnchorWorld Lab → http://{args.host}:{args.port}/")
    print(f"[lab] outputs root: {OUTPUTS}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[lab] bye")


if __name__ == "__main__":
    main()
