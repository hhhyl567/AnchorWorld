"""build_gallery.py —— 扫描 outputs/ 下所有 3DGS 场景，生成暗色 gallery HTML。

- 每个场景一张卡片：orbit.mp4 预览、N/bbox/文件大小、Open in Viewer 链接
- viewer 链接直接跳 /viewer/index.html?asset=../outputs/<scene>/gaussians_scene.splat
  (与 viewer/serve.py 的静态挂载兼容)
- 同时写 manifest.json，方便 UI / CI 二次消费

用法：
    python scripts/build_gallery.py                          # 默认 outputs → outputs/gallery
    python scripts/build_gallery.py --outputs outputs \\
        --out outputs/gallery --title "StyleMorphWorld Build12"

启动查看：
    python viewer/serve.py --port 8000
    # http://localhost:8000/outputs/gallery/index.html
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

try:
    from plyfile import PlyData  # type: ignore
    _HAS_PLYFILE = True
except Exception:  # pragma: no cover - optional; only used for extra stats
    _HAS_PLYFILE = False

# core/ is a sibling of scripts/. When build_gallery.py is invoked as a script
# (not as `python -m scripts.build_gallery`), core.* imports miss without this.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Build25: sparkline SVG helper — lazy import inside functions so tests that
# want to skip history can still import scripts.build_gallery without the
# whole baseline_history stack present.


@dataclass
class SceneCard:
    """一个场景对应 gallery 里的一张卡片。所有路径都相对 gallery/index.html。"""

    name: str
    scene_dir_rel: str
    ply_rel: Optional[str] = None
    splat_rel: Optional[str] = None
    orbit_rel: Optional[str] = None
    poster_rel: Optional[str] = None
    extra_videos: List[dict] = field(default_factory=list)  # [{name, rel}]
    # 卡片可切换的镜头预设（orbit / dolly_in / dual_ring / arc / spline /
    # top_down 等）。Build16 起卡片主视频改为 chip 切换所有 preset，之前只
    # 播 orbit.mp4、其它 mp4 埋在下面的 links 里，用户看不到。
    # 每项 {name, rel}；顺序保证 orbit 在前（如有）+ 其它 mp4 按字母序。
    preset_videos: List[dict] = field(default_factory=list)
    n_gaussians: Optional[int] = None
    bbox_size: Optional[float] = None
    ply_bytes: Optional[int] = None
    splat_bytes: Optional[int] = None
    # summarised eval_report.json (see scripts/eval_tile_quality.py)
    eval_summary: Optional[dict] = None
    # Build25: baseline-history trend rows per metric (from
    # core.baseline_history.metric_trend). Card renders these as inline SVG
    # sparklines; manifest keeps them raw for downstream consumers.
    # Empty dict = no history configured / no archive found. Missing keys means
    # that metric was never captured in any snapshot.
    sparklines: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# scanning
# ---------------------------------------------------------------------------


def _ply_stats(ply_path: Path) -> tuple[Optional[int], Optional[float]]:
    """Return (N, bbox_size) or (None, None) if plyfile missing / read fails."""
    if not _HAS_PLYFILE:
        return None, None
    try:
        ply = PlyData.read(str(ply_path))
        v = ply["vertex"]
        n = int(len(v))
        # bbox — cheap, just use min/max of xyz
        import numpy as np
        xyz = np.stack([v["x"], v["y"], v["z"]], axis=1)
        size = float((xyz.max(0) - xyz.min(0)).max())
        return n, size
    except Exception as e:  # noqa: BLE001
        print(f"[gallery] warn: could not stat {ply_path}: {e}")
        return None, None


def _rel_to(target: Path, base: Path) -> str:
    """POSIX-style relative path from `base` to `target` (uses .. as needed)."""
    return os.path.relpath(str(target), str(base)).replace(os.sep, "/")


def _load_eval_summary(scene_dir: Path) -> Optional[dict]:
    """Read eval_report.json → compact summary for gallery card / manifest.

    Returns None if no report or unreadable. The compact form drops the big
    per_tile array and only keeps aggregate counters we surface in the UI.
    """
    report_path = scene_dir / "eval_report.json"
    if not report_path.exists():
        return None
    try:
        with report_path.open() as f:
            data = json.load(f)
    except Exception as e:  # noqa: BLE001
        print(f"[gallery] warn: could not read {report_path}: {e}")
        return None
    return {
        "grid": data.get("grid"),
        "total_points": data.get("total_points"),
        "k_histogram": data.get("k_histogram", {}),
        "timing_by_k": data.get("timing_by_k", {}),
        "morph_summary": data.get("morph_summary", {}),
        "seam_signals": data.get("seam_signals", {}),
        # Build20: gate verdict (see core/quality_gates.py). Compact — we drop
        # per-check detail here and let the CLI or manifest surface it. Only
        # the overall status + counters go on the gallery chip.
        "gate_verdict": {
            k: (data.get("gate_verdict") or {}).get(k)
            for k in ("status", "n_pass", "n_warn", "n_fail", "n_skip", "n_missing")
        } if data.get("gate_verdict") else None,
        # Keep the failing/warning checks so tooltips/manifest can drill in.
        "gate_worst": _pick_worst_check(data.get("gate_verdict") or {}),
        # Build21: baseline delta verdict + worst-Δ metric for the chip
        # tooltip. Same compact shape as gate: status + counters only.
        "baseline_verdict": {
            k: (data.get("baseline_verdict") or {}).get(k)
            for k in ("status", "n_ok", "n_warn", "n_regress",
                      "n_improve", "n_missing", "n_skip")
        } if data.get("baseline_verdict") else None,
        "baseline_worst": (data.get("baseline_verdict") or {}).get("worst"),
    }


def _pick_worst_check(verdict: dict) -> Optional[dict]:
    """Return the highest-severity check (fail > warn); None if all pass/skip."""
    rank = {"fail": 2, "warn": 1, "pass": 0, "skip": -1, "missing": -1}
    best = None
    for c in verdict.get("checks", []) or []:
        r = rank.get(c.get("status"), -1)
        if r < 1:
            continue
        if best is None or rank.get(c["status"]) > rank.get(best["status"]):
            best = c
    return best


def discover_scenes(outputs_root: Path, gallery_dir: Path,
                    ply_name: str = "gaussians_scene.ply",
                    history: Optional[list] = None) -> List[SceneCard]:
    """Find every scene under outputs_root that has ply_name.

    Extra videos: any *.mp4 in the scene dir other than orbit.mp4 becomes an
    extra card entry (dolly / spline / etc.)

    ``history`` is an optional list of ``HistorySnapshot`` from
    ``core.baseline_history.load_history``. When present, each card gets a
    ``sparklines`` dict of ``{metric_dotted: metric_trend_rows}`` for the
    metrics in ``core.gallery_sparkline.SPARKLINE_METRICS``. When None, cards
    get an empty sparkline dict and the UI simply omits the chip.
    """
    # Lazy import so scripts.build_gallery is importable without the history
    # stack (a few narrow unit tests monkey-patch or skip it).
    spark_rows_fn = None
    if history:
        from core.gallery_sparkline import sparkline_rows_for_scene as spark_rows_fn  # noqa: E501

    cards: List[SceneCard] = []
    for ply in sorted(outputs_root.rglob(ply_name)):
        scene_dir = ply.parent
        # skip gallery itself if nested under outputs
        if gallery_dir in scene_dir.parents or scene_dir == gallery_dir:
            continue
        splat = scene_dir / "gaussians_scene.splat"
        orbit = scene_dir / "orbit.mp4"
        poster = scene_dir / "poster.jpg"
        n, size = _ply_stats(ply)

        # collect other mp4s (dolly / dual_ring / spline / arc / top_down)
        extras = []
        preset_videos: List[dict] = []
        # orbit first if present, so it's the default chip
        if orbit.exists():
            preset_videos.append({"name": "orbit", "rel": _rel_to(orbit, gallery_dir)})
        for mp4 in sorted(scene_dir.glob("*.mp4")):
            if mp4.name == "orbit.mp4":
                continue
            entry = {"name": mp4.stem, "rel": _rel_to(mp4, gallery_dir)}
            extras.append(entry)
            preset_videos.append(entry)

        sparks = {}
        if spark_rows_fn is not None:
            sparks = spark_rows_fn(history, scene_dir.name)

        cards.append(SceneCard(
            name=scene_dir.name,
            scene_dir_rel=_rel_to(scene_dir, gallery_dir),
            ply_rel=_rel_to(ply, gallery_dir),
            splat_rel=_rel_to(splat, gallery_dir) if splat.exists() else None,
            orbit_rel=_rel_to(orbit, gallery_dir) if orbit.exists() else None,
            poster_rel=_rel_to(poster, gallery_dir) if poster.exists() else None,
            extra_videos=extras,
            preset_videos=preset_videos,
            n_gaussians=n,
            bbox_size=size,
            ply_bytes=ply.stat().st_size if ply.exists() else None,
            splat_bytes=splat.stat().st_size if splat.exists() else None,
            eval_summary=_load_eval_summary(scene_dir),
            sparklines=sparks,
        ))
    return cards


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------


def _fmt_bytes(n: Optional[int]) -> str:
    if n is None:
        return "—"
    if n < 1024:
        return f"{n} B"
    if n < 1024 ** 2:
        return f"{n/1024:.1f} KB"
    if n < 1024 ** 3:
        return f"{n/1024**2:.1f} MB"
    return f"{n/1024**3:.2f} GB"


def _fmt_int(n: Optional[int]) -> str:
    return f"{n:,}" if isinstance(n, int) else "—"


_HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  :root {{
    --bg: #0b0d10;
    --panel: #14181d;
    --border: #22282f;
    --fg: #dfe4ea;
    --dim: #8a95a3;
    --link: #6cd4ff;
  }}
  html, body {{ margin: 0; padding: 0; background: var(--bg); color: var(--fg);
                font-family: -apple-system, "Segoe UI", Roboto, monospace; }}
  header {{ padding: 18px 28px; border-bottom: 1px solid var(--border); }}
  header h1 {{ margin: 0; font-size: 20px; font-weight: 600; }}
  header .sub {{ color: var(--dim); font-size: 12px; margin-top: 4px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center;
               padding: 10px 28px; border-bottom: 1px solid var(--border);
               font-size: 12px; background: var(--panel); }}
  .controls input, .controls select {{ background: var(--bg); color: var(--fg);
                border: 1px solid var(--border); padding: 4px 8px;
                font-family: inherit; font-size: 12px; }}
  .controls label {{ display: flex; align-items: center; gap: 4px; }}
  .controls .count {{ color: var(--dim); margin-left: auto; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr));
           gap: 18px; padding: 24px 28px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
           overflow: hidden; display: flex; flex-direction: column; }}
  .card.hidden {{ display: none; }}
  .card video {{ width: 100%; background: #000; display: block; }}
  .card .poster {{ width: 100%; display: block; background: #000; }}
  .card .placeholder {{ padding: 60px 12px; text-align: center; color: var(--dim);
                        background: #000; font-size: 12px; }}
  .card .body {{ padding: 12px 14px; }}
  .card h3 {{ margin: 0 0 6px 0; font-size: 14px; font-weight: 600; }}
  .card .meta {{ font-size: 11px; color: var(--dim); line-height: 1.6; }}
  .card .meta code {{ color: var(--fg); }}
  .card .links {{ margin-top: 10px; font-size: 12px; display: flex; flex-wrap: wrap; gap: 6px 12px; }}
  .card .links a {{ color: var(--link); text-decoration: none; }}
  .card .links a:hover {{ text-decoration: underline; }}
  .card .presets {{ display: flex; flex-wrap: wrap; gap: 4px; padding: 6px 10px 0 10px;
                   background: var(--panel); }}
  .card .chip {{ font-size: 10px; color: var(--dim); background: #1a2028;
                 border: 1px solid var(--border); border-radius: 3px;
                 padding: 2px 6px; cursor: pointer; user-select: none; }}
  .card .chip:hover {{ color: var(--fg); }}
  .card .chip.active {{ background: #1f2f42; color: var(--link);
                        border-color: #345; }}
  .badge {{ display: inline-block; padding: 1px 6px; border-radius: 3px;
            background: #1f2731; color: var(--dim); font-size: 10px; margin-right: 4px; }}
  /* Build20: gate chip color-codes overall pass/warn/fail so a regression
     jumps off the page. Tooltip on hover has the offending metric+value. */
  .badge.gate {{ font-weight: 600; }}
  .badge.gate-pass {{ background: #143823; color: #7fe0a5; }}
  .badge.gate-warn {{ background: #3a2f14; color: #f5c56b; }}
  .badge.gate-fail {{ background: #40161c; color: #ff8080; }}
  .badge.gate-skip {{ background: #1f2731; color: var(--dim); }}
  /* Build21: baseline delta chip. Distinct palette from gate so a card can
     show both without confusion. regress = red (worse than snapshot),
     improve = teal, ok = neutral grey. */
  .badge.base {{ font-weight: 600; }}
  .badge.base-ok {{ background: #1a2231; color: #a3b3c7; }}
  .badge.base-warn {{ background: #3a2814; color: #f5b56b; }}
  .badge.base-regress {{ background: #40161c; color: #ff8080;
                          border: 1px dashed #a03040; }}
  .badge.base-improve {{ background: #12363a; color: #6cd4d4; }}
  .badge.base-skip {{ background: #1f2731; color: var(--dim); }}
  .badge.base-missing_baseline {{ background: #1f2731; color: var(--dim); }}
  /* Build25: baseline history sparkline chip. Inline SVG polyline with a dot
     at the last (current) point. Color follows direction — higher_worse
     borrows the same red hue as base-regress so a red-climbing sparkline
     jumps out; lower_worse reuses the teal from base-improve. */
  .badge.spark {{ padding: 1px 4px; display: inline-flex; align-items: center;
                  gap: 4px; color: var(--dim); background: #14181d; }}
  .badge.spark .spark-svg {{ display: inline-block; vertical-align: middle; }}
  .badge.spark .spark-svg.dir-higher_worse {{ color: #ff8080; }}
  .badge.spark .spark-svg.dir-lower_worse  {{ color: #6cd4d4; }}
  .badge.spark .spark-svg.dir-neutral      {{ color: #a3b3c7; }}
  .badge.spark .current-dot {{ r: 2.2; }}
  /* Build26: gallery-level health banner. Sits below the header sub-line and
     rolls up gate/baseline counters across every card. Users open the page
     and see "5 pass · 1 warn · 0 fail" without scrolling through cards. */
  .banner {{ margin-top: 8px; display: flex; flex-wrap: wrap; gap: 16px;
             font-size: 11px; color: var(--dim); }}
  .banner .group {{ display: inline-flex; gap: 6px; align-items: baseline; }}
  .banner .group b {{ color: var(--fg); font-weight: 600; }}
  .banner .pill {{ padding: 1px 6px; border-radius: 3px;
                   background: #1f2731; color: var(--dim); }}
  .banner .pill.pass {{ background: #143823; color: #7fe0a5; }}
  .banner .pill.warn {{ background: #3a2f14; color: #f5c56b; }}
  .banner .pill.fail {{ background: #40161c; color: #ff8080; }}
  .banner .pill.regress {{ background: #40161c; color: #ff8080;
                            border: 1px dashed #a03040; }}
  .banner .pill.improve {{ background: #12363a; color: #6cd4d4; }}
  .banner .pill.ok {{ background: #1a2231; color: #a3b3c7; }}
  .banner .worst {{ color: var(--dim); }}
  .banner .worst code {{ color: var(--fg); }}
  footer {{ padding: 12px 28px; color: var(--dim); font-size: 11px; border-top: 1px solid var(--border); }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <div class="sub">{sub} &nbsp;·&nbsp; <a style="color:var(--link)" href="compare.html">compare two scenes →</a></div>
  {banner_html}
</header>
<div class="controls">
  <label>search <input id="q" type="search" placeholder="name or dir…" size="18"></label>
  <label>sort by
    <select id="sort">
      <option value="name">name</option>
      <option value="n">N (points)</option>
      <option value="bbox">bbox</option>
      <option value="size">splat bytes</option>
    </select>
  </label>
  <label><input type="checkbox" id="f-orbit"> has orbit</label>
  <label><input type="checkbox" id="f-morph"> has morph tiles</label>
  <label>gate
    <select id="f-gate">
      <option value="">any</option>
      <option value="pass">✓ pass</option>
      <option value="warn">⚠ warn</option>
      <option value="fail">✗ fail</option>
      <option value="!pass">warn+fail</option>
    </select>
  </label>
  <label>baseline
    <select id="f-baseline">
      <option value="">any</option>
      <option value="ok">= ok</option>
      <option value="warn">↑ warn</option>
      <option value="regress">↑↑ regress</option>
      <option value="improve">↓ improve</option>
      <option value="!ok">warn+regress</option>
    </select>
  </label>
  <span class="count" id="visible-count"></span>
</div>
<div class="grid" id="scene-grid">
{cards_html}
</div>
<footer>generated by <code>scripts/build_gallery.py</code> · {n_scenes} scene(s)</footer>
<script>
// Client-side filter / sort. Each card has data-* attrs written by
// build_gallery.py; we never re-fetch — everything is inline.
const grid = document.getElementById("scene-grid");
const cards = Array.from(grid.querySelectorAll(".card"));
const qEl = document.getElementById("q");
const sortEl = document.getElementById("sort");
const orbitEl = document.getElementById("f-orbit");
const morphEl = document.getElementById("f-morph");
const gateEl = document.getElementById("f-gate");
const baseEl = document.getElementById("f-baseline");
const countEl = document.getElementById("visible-count");
function num(v) {{ const x = parseFloat(v); return Number.isFinite(x) ? x : -1; }}
function apply() {{
  const q = (qEl.value || "").toLowerCase().trim();
  const wantOrbit = orbitEl.checked;
  const wantMorph = morphEl.checked;
  const wantGate = gateEl.value;
  const wantBase = baseEl.value;
  let shown = 0;
  for (const c of cards) {{
    const name = (c.dataset.name || "").toLowerCase();
    const dir = (c.dataset.dir || "").toLowerCase();
    const hasOrbit = c.dataset.hasOrbit === "1";
    const hasMorph = num(c.dataset.morph) > 0;
    const gate = c.dataset.gate || "";
    const base = c.dataset.baseline || "";
    let ok = true;
    if (q && !(name.includes(q) || dir.includes(q))) ok = false;
    if (wantOrbit && !hasOrbit) ok = false;
    if (wantMorph && !hasMorph) ok = false;
    if (wantGate === "!pass") {{
      if (gate !== "warn" && gate !== "fail") ok = false;
    }} else if (wantGate) {{
      if (gate !== wantGate) ok = false;
    }}
    if (wantBase === "!ok") {{
      if (base !== "warn" && base !== "regress") ok = false;
    }} else if (wantBase) {{
      if (base !== wantBase) ok = false;
    }}
    c.classList.toggle("hidden", !ok);
    if (ok) shown++;
  }}
  countEl.textContent = shown + " / " + cards.length + " scenes";
  // sort visible + hidden together; hidden ones just fall to bottom silently
  const key = sortEl.value;
  const sorted = cards.slice().sort((a, b) => {{
    if (key === "name") return (a.dataset.name || "").localeCompare(b.dataset.name || "");
    // numeric: descending (biggest scenes first)
    const attr = key === "n" ? "n" : key === "bbox" ? "bbox" : "size";
    return num(b.dataset[attr]) - num(a.dataset[attr]);
  }});
  for (const c of sorted) grid.appendChild(c);
}}
[qEl, sortEl, orbitEl, morphEl, gateEl, baseEl].forEach(el => el.addEventListener("input", apply));
apply();

// -------- Preset chip switcher --------
// Each card's chip row swaps the <video>.src to a sibling preset (dolly_in /
// arc / spline / top_down / …). Cheap, no re-fetching manifest; just DOM.
// Build16 adds this so the ~5 non-orbit renders per scene are actually
// discoverable — before, they were link-only under the card body.
grid.addEventListener("click", (e) => {{
  const chip = e.target.closest(".chip");
  if (!chip) return;
  const card = chip.closest(".card");
  if (!card) return;
  const video = card.querySelector("video");
  if (!video) return;
  const src = chip.dataset.src;
  if (!src) return;
  // Only reload if actually switching — reassigning the same src restarts
  // playback and flashes the poster on some browsers.
  const cur = video.getAttribute("src") || "";
  if (cur !== src) {{
    video.setAttribute("src", src);
    video.load();
    video.play().catch(() => {{}});   // autoplay may be blocked; ignore
  }}
  for (const c of card.querySelectorAll(".chip")) c.classList.toggle("active", c === chip);
}});
</script>
</body>
</html>
"""


def _viewer_url(gallery_dir: Path, project_root: Path, splat_or_ply_rel: str) -> str:
    """Build a URL that reaches viewer/index.html?asset=<rel>.

    The `asset` value is a URL served by viewer/serve.py from the project root
    (default `/root/gpufree-data/StyleMorphWorld`). So we need the path relative
    to `project_root`, prefixed with `/`.
    """
    # splat_or_ply_rel is relative to gallery_dir. Resolve absolute, then to project_root.
    abs_path = (gallery_dir / splat_or_ply_rel).resolve()
    try:
        rel_to_proj = abs_path.relative_to(project_root)
    except ValueError:
        # Outside project root — fall back to a file:// URL; won't work in-browser
        # under serve.py but at least the link isn't silently broken.
        return f"file://{abs_path}"
    viewer_url = f"/{rel_to_proj.as_posix()}"
    viewer_page = "/viewer/index.html"
    return f"{viewer_page}?asset={viewer_url}"


def _card_html(card: SceneCard, gallery_dir: Path, project_root: Path) -> str:
    # video / placeholder
    if card.orbit_rel:
        poster_attr = (f' poster="{html.escape(card.poster_rel)}"'
                       if card.poster_rel else "")
        media = (f'<video src="{html.escape(card.orbit_rel)}"{poster_attr} '
                 f'muted autoplay loop playsinline preload="metadata"></video>')
    elif card.poster_rel:
        media = (f'<img class="poster" src="{html.escape(card.poster_rel)}" '
                 f'alt="{html.escape(card.name)} poster"/>')
    else:
        media = '<div class="placeholder">no orbit.mp4 — run scripts/render_orbit_video.py</div>'

    # Preset chip row — swaps video src client-side (see script at page bottom).
    # Only rendered when there are ≥2 mp4s in the scene; a single-video card
    # doesn't need a chip. Chips are ordered orbit-first (from discover_scenes).
    presets_html = ""
    if card.preset_videos and len(card.preset_videos) >= 2:
        chip_bits = []
        for i, p in enumerate(card.preset_videos):
            active = " active" if i == 0 else ""
            chip_bits.append(
                f'<span class="chip{active}" data-src="{html.escape(p["rel"])}">'
                f'{html.escape(p["name"])}</span>'
            )
        presets_html = f'<div class="presets">{"".join(chip_bits)}</div>'

    # links — assets only (mp4s promoted to chips above)
    links = []
    asset_rel = card.splat_rel or card.ply_rel
    if asset_rel:
        links.append(f'<a href="{html.escape(_viewer_url(gallery_dir, project_root, asset_rel))}">Open in Viewer</a>')
    if card.ply_rel:
        links.append(f'<a href="{html.escape(card.ply_rel)}">.ply</a>')
    if card.splat_rel:
        links.append(f'<a href="{html.escape(card.splat_rel)}">.splat</a>')

    meta_lines = [
        f'<span class="badge">N</span><code>{_fmt_int(card.n_gaussians)}</code>',
        f'<span class="badge">bbox</span><code>'
        f'{card.bbox_size:.2f}</code>' if card.bbox_size is not None
        else '<span class="badge">bbox</span><code>—</code>',
        f'<span class="badge">ply</span><code>{_fmt_bytes(card.ply_bytes)}</code>',
        f'<span class="badge">splat</span><code>{_fmt_bytes(card.splat_bytes)}</code>',
    ]

    # eval line — only when we have anything worth showing
    eval_line = ""
    if card.eval_summary:
        es = card.eval_summary
        chunks: List[str] = []
        grid = es.get("grid")
        if grid:
            chunks.append(f'<span class="badge">grid</span><code>{grid[0]}×{grid[1]}</code>')
        khist = es.get("k_histogram") or {}
        if khist:
            # sort numerically by K (dict keys may be str after json roundtrip)
            items = sorted(khist.items(), key=lambda kv: int(kv[0]))
            khist_str = ", ".join(f"K={k}:{v}" for k, v in items)
            chunks.append(f'<span class="badge">K</span><code>{html.escape(khist_str)}</code>')
        ms = es.get("morph_summary") or {}
        if ms.get("num_morph_tiles"):
            drift = ms.get("centroid_drift_mean")
            drift_str = f"{drift:.3f}" if isinstance(drift, (int, float)) else "—"
            chunks.append(
                f'<span class="badge">morph</span>'
                f'<code>{ms["num_morph_tiles"]} tiles · drift {drift_str}</code>'
            )
        # Build18: seam_delta chip so gallery visitors can see the edge_fade
        # effect at a glance. More negative = seam more feathered (translucent).
        seam = es.get("seam_signals") or {}
        if isinstance(seam, dict) and "seam_delta_median" in seam:
            delta = seam["seam_delta_median"]
            if isinstance(delta, (int, float)):
                chunks.append(
                    f'<span class="badge">seam Δ</span>'
                    f'<code>{delta:+.2f}</code>'
                )
        tot = es.get("total_points")
        if tot:
            chunks.append(f'<span class="badge">pts</span><code>{tot:,}</code>')
        # Build20: gate verdict chip. ✓ / ⚠ / ✗ / · (skip). Tooltip carries
        # the worst-metric detail so users can eyeball what regressed without
        # opening eval_report.json.
        gv = es.get("gate_verdict") or {}
        gv_status = gv.get("status")
        if gv_status:
            icon = {"pass": "✓", "warn": "⚠", "fail": "✗", "skip": "·"}.get(gv_status, "?")
            cls = f"gate gate-{gv_status}"
            worst = es.get("gate_worst")
            if worst:
                tip = (f"{worst.get('metric')}={worst.get('value'):.4f} "
                       f"({worst.get('reason')})")
            else:
                tip = (f"pass {gv.get('n_pass', 0)} · warn {gv.get('n_warn', 0)} · "
                       f"fail {gv.get('n_fail', 0)} · skip {gv.get('n_skip', 0)}")
            chunks.append(
                f'<span class="badge {cls}" title="{html.escape(tip)}">'
                f'{icon} gate</span><code>{gv_status}</code>'
            )
        # Build21: baseline delta chip. Sits next to gate — same card can show
        # "gate pass" while flagging "baseline regress" if a metric is under
        # gate threshold but has drifted well beyond baseline.
        bv = es.get("baseline_verdict") or {}
        bv_status = bv.get("status")
        if bv_status:
            bicon = {"ok": "=", "warn": "↑", "regress": "↑↑",
                     "improve": "↓", "skip": "·",
                     "missing_baseline": "?"}.get(bv_status, "?")
            bcls = f"base base-{bv_status}"
            bworst = es.get("baseline_worst")
            if bworst and bworst.get("status") in ("regress", "warn", "improve"):
                bv_bl = bworst.get("baseline")
                bv_cur = bworst.get("current")
                bv_dl = bworst.get("delta")
                bv_rel = bworst.get("rel_delta")
                # Compact but informative: metric  base→cur  Δ  (rel%)
                bl_str = f"{bv_bl:.4g}" if isinstance(bv_bl, (int, float)) else "?"
                cur_str = f"{bv_cur:.4g}" if isinstance(bv_cur, (int, float)) else "?"
                dl_str = f"{bv_dl:+.4g}" if isinstance(bv_dl, (int, float)) else "?"
                rel_str = (f" ({bv_rel:+.1%})"
                           if isinstance(bv_rel, (int, float)) else "")
                btip = (f"{bworst.get('metric')}  {bl_str}→{cur_str}  "
                        f"Δ={dl_str}{rel_str}  [{bworst.get('status')}]")
                # Build23: also surface *which* config layer supplied the tol,
                # so tooltip readers can tell "this metric was judged under a
                # per-metric override" without reading configs.
                tol_val = bworst.get("tol")
                tsrc = bworst.get("tol_source") or {}
                # Only add the source annotation when at least one knob comes
                # from a non-default layer — otherwise it's just noise.
                interesting = {v for v in tsrc.values()
                               if v and v not in ("default", "fallback")}
                if tol_val is not None:
                    tol_str = (f"{tol_val:.4g}"
                               if isinstance(tol_val, (int, float)) else "?")
                    btip += f"  tol={tol_str}"
                    if interesting:
                        src_str = (f"abs={tsrc.get('abs_tol', '-')}"
                                   f"/rel={tsrc.get('rel_tol', '-')}"
                                   f"/×={tsrc.get('regress_mult', '-')}")
                        btip += f" [{src_str}]"
            else:
                btip = (f"ok {bv.get('n_ok', 0)} · warn {bv.get('n_warn', 0)} · "
                        f"regress {bv.get('n_regress', 0)} · "
                        f"improve {bv.get('n_improve', 0)} · "
                        f"missing {bv.get('n_missing', 0)}")
            chunks.append(
                f'<span class="badge {bcls}" title="{html.escape(btip)}">'
                f'{bicon} Δbase</span><code>{bv_status}</code>'
            )
        # Build25: baseline history sparklines. Each SPARKLINE_METRICS spec
        # gets its own chip only if we have ≥2 real data points; single-point
        # or all-missing renders as empty string and is skipped here.
        if card.sparklines:
            from core.gallery_sparkline import (
                SPARKLINE_METRICS, build_sparkline_svg,
            )
            for spec in SPARKLINE_METRICS:
                rows = card.sparklines.get(spec["metric"]) or []
                svg = build_sparkline_svg(rows, direction=spec["direction"])
                if not svg:
                    continue
                chunks.append(
                    f'<span class="badge spark">'
                    f'{html.escape(spec["label"])} {svg}</span>'
                )
        if chunks:
            eval_line = "<br/>" + " &nbsp; ".join(chunks)

    # data-* attrs the client-side filter/sort script reads. We keep them
    # numeric-string so parseFloat works without extra munging; missing values
    # go out as "" (parseFloat → NaN → treated as -1 in the JS sort).
    n_attr = str(card.n_gaussians) if card.n_gaussians is not None else ""
    bbox_attr = f"{card.bbox_size:.4f}" if card.bbox_size is not None else ""
    size_attr = str(card.splat_bytes or card.ply_bytes or "")
    morph_tiles = 0
    gate_status = ""
    baseline_status = ""
    if card.eval_summary:
        morph_tiles = int((card.eval_summary.get("morph_summary") or {}).get("num_morph_tiles") or 0)
        gate_status = ((card.eval_summary.get("gate_verdict") or {}).get("status") or "")
        baseline_status = ((card.eval_summary.get("baseline_verdict") or {}).get("status") or "")
    data_attrs = (
        f'data-name="{html.escape(card.name)}" '
        f'data-dir="{html.escape(card.scene_dir_rel)}" '
        f'data-n="{n_attr}" data-bbox="{bbox_attr}" data-size="{size_attr}" '
        f'data-has-orbit="{"1" if card.orbit_rel else "0"}" '
        f'data-morph="{morph_tiles}" '
        f'data-gate="{html.escape(gate_status)}" '
        f'data-baseline="{html.escape(baseline_status)}"'
    )

    return f"""  <div class="card" {data_attrs}>
    {media}
    {presets_html}
    <div class="body">
      <h3>{html.escape(card.name)}</h3>
      <div class="meta">{' &nbsp; '.join(meta_lines)}{eval_line}<br/>
        <span class="badge">dir</span><code>{html.escape(card.scene_dir_rel)}</code>
      </div>
      <div class="links">{' '.join(links) if links else '<span class="meta">no assets</span>'}</div>
    </div>
  </div>"""


def _banner_html(summary: Optional[dict]) -> str:
    """Render the gallery health banner from health_summary.summarize_manifest.

    None → empty string (banner is optional). We deliberately keep every count
    visible (even 0) so a fresh reader can see the shape at once; only
    `unknown` is hidden when 0 to keep the row tidy.
    """
    if not summary:
        return ""
    gate = summary.get("gate") or {}
    base = summary.get("baseline") or {}

    def _pill(cls: str, label: str, n: int) -> str:
        return f'<span class="pill {cls}">{label} {n}</span>'

    gate_pills = [
        _pill("pass", "✓ pass", gate.get("pass", 0)),
        _pill("warn", "⚠ warn", gate.get("warn", 0)),
        _pill("fail", "✗ fail", gate.get("fail", 0)),
        _pill("", "· skip", gate.get("skip", 0)),
    ]
    if gate.get("unknown", 0):
        gate_pills.append(_pill("", "? unknown", gate["unknown"]))

    base_pills = [
        _pill("ok", "= ok", base.get("ok", 0)),
        _pill("warn", "↑ warn", base.get("warn", 0)),
        _pill("regress", "↑↑ regress", base.get("regress", 0)),
        _pill("improve", "↓ improve", base.get("improve", 0)),
    ]
    if base.get("missing_baseline", 0):
        base_pills.append(_pill("", "? missing_bl",
                                base["missing_baseline"]))
    if base.get("skip", 0):
        base_pills.append(_pill("", "· skip", base["skip"]))
    if base.get("unknown", 0):
        base_pills.append(_pill("", "? unknown", base["unknown"]))

    # Worst-offender preview: at most 2 names, tooltip carries full detail.
    worst_bits: list[str] = []
    for w in (summary.get("gate_worst") or [])[:2]:
        tip = w.get("metric") or ""
        val = w.get("value")
        if isinstance(val, (int, float)):
            tip = f"{tip}={val:.4g}"
        if w.get("reason"):
            tip = f"{tip} ({w['reason']})"
        worst_bits.append(
            f'<span title="{html.escape(tip)}">'
            f'<code>{html.escape(w["name"])}</code>·{w["status"]}</span>'
        )
    for w in (summary.get("baseline_worst") or [])[:2]:
        parts = [w.get("metric") or ""]
        if isinstance(w.get("baseline"), (int, float)) and isinstance(w.get("current"), (int, float)):
            parts.append(f"{w['baseline']:.4g}→{w['current']:.4g}")
        if isinstance(w.get("delta"), (int, float)):
            parts.append(f"Δ={w['delta']:+.4g}")
        tip = "  ".join(p for p in parts if p)
        worst_bits.append(
            f'<span title="{html.escape(tip)}">'
            f'<code>{html.escape(w["name"])}</code>·Δbase {w["status"]}</span>'
        )
    worst_html = ""
    if worst_bits:
        worst_html = ('<span class="group worst"><b>worst:</b> '
                      + " · ".join(worst_bits) + '</span>')

    return (
        '<div class="banner" id="health-banner">'
        f'<span class="group"><b>{summary.get("n_scenes", 0)} scenes</b></span>'
        f'<span class="group"><b>gate:</b>'
        f'{"".join(gate_pills)}</span>'
        f'<span class="group"><b>baseline:</b>'
        f'{"".join(base_pills)}</span>'
        f'{worst_html}'
        '</div>'
    )


def render_html(cards: List[SceneCard], gallery_dir: Path, project_root: Path,
                title: str, sub: str,
                summary: Optional[dict] = None) -> str:
    cards_html = "\n".join(_card_html(c, gallery_dir, project_root) for c in cards)
    return _HTML_TEMPLATE.format(
        title=html.escape(title),
        sub=html.escape(sub),
        banner_html=_banner_html(summary),
        cards_html=cards_html or '<p style="padding:20px;color:#8a95a3">'
                                 'no scenes with gaussians_scene.ply found.</p>',
        n_scenes=len(cards),
    )


# ---------------------------------------------------------------------------
# compare page
# ---------------------------------------------------------------------------


_COMPARE_HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{title} — compare</title>
<style>
  :root {{
    --bg: #0b0d10; --panel: #14181d; --border: #22282f;
    --fg: #dfe4ea; --dim: #8a95a3; --link: #6cd4ff;
  }}
  html, body {{ margin: 0; padding: 0; background: var(--bg); color: var(--fg);
                font-family: -apple-system, "Segoe UI", Roboto, monospace;
                height: 100%; overflow: hidden; }}
  header {{ padding: 10px 20px; border-bottom: 1px solid var(--border);
            display: flex; gap: 16px; align-items: center; flex-wrap: wrap;
            font-size: 12px; }}
  header h1 {{ margin: 0; font-size: 14px; font-weight: 600; }}
  header a {{ color: var(--link); text-decoration: none; }}
  header select {{ background: var(--panel); color: var(--fg);
                   border: 1px solid var(--border); padding: 4px 8px;
                   font-family: inherit; font-size: 12px; }}
  #panes {{ display: grid; grid-template-columns: 1fr 1fr;
            height: calc(100vh - 48px); gap: 2px; background: var(--border); }}
  .pane {{ background: #000; position: relative; display: flex; flex-direction: column; }}
  .pane .label {{ position: absolute; top: 6px; left: 6px; z-index: 5;
                  background: rgba(0,0,0,0.6); padding: 4px 8px; border-radius: 3px;
                  font-size: 11px; color: var(--fg); }}
  .pane iframe {{ flex: 1; border: 0; width: 100%; background: #000; }}
  .empty {{ display: flex; align-items: center; justify-content: center;
            width: 100%; height: 100%; color: var(--dim); font-size: 12px; }}
</style>
</head>
<body>
<header>
  <h1>Compare two scenes</h1>
  <label>Left: <select id="pick-left"></select></label>
  <label>Right: <select id="pick-right"></select></label>
  <label style="display:flex;align-items:center;gap:4px">
    <input type="checkbox" id="sync-cam"> 🔗 sync cameras
  </label>
  <a href="index.html">← back to gallery</a>
  <span id="status" style="color:var(--dim)"></span>
</header>
<div id="panes">
  <div class="pane"><div class="label" id="label-left">—</div><div class="empty" id="empty-left">pick a scene</div><iframe id="iframe-left" style="display:none"></iframe></div>
  <div class="pane"><div class="label" id="label-right">—</div><div class="empty" id="empty-right">pick a scene</div><iframe id="iframe-right" style="display:none"></iframe></div>
</div>

<script>
// Data: written inline at build time so compare.html works even if
// manifest.json fetch races the JS boot. Also usable when opened by file://
// (viewer iframe won't render but the picker still populates).
const MANIFEST = {manifest_json};
const PROJECT_ROOT = MANIFEST.project_root;

function viewerUrl(scene) {{
  // Prefer .splat, fall back to .ply. `scene_dir_rel` is relative to
  // gallery/, and the viewer is served at project root, so we resolve
  // to the scene dir and pick the asset name.
  const rel = scene.splat_rel || scene.ply_rel;
  if (!rel) return null;
  // rel is relative to gallery dir (e.g. "../3x3_images/gaussians_scene.splat")
  // The viewer link must be relative to the project root — same trick
  // as _viewer_url in build_gallery.py. From compare.html (inside
  // outputs/gallery/), the same "../<scene>/asset" path also resolves to
  // "/outputs/<scene>/asset" when served from the project root. Simplest:
  // strip leading "../" and prepend "/outputs/".
  //   "../<scene>/foo" → "/outputs/<scene>/foo"
  let abs = rel.replace(/^\\.\\.\\//, "/outputs/");
  return "/viewer/index.html?asset=" + abs;
}}

function scenesByName() {{
  const map = {{}};
  for (const s of MANIFEST.scenes) map[s.name] = s;
  return map;
}}

const SCENES = scenesByName();

function populate(select) {{
  select.innerHTML = "";
  const empty = document.createElement("option");
  empty.value = ""; empty.textContent = "— pick —";
  select.appendChild(empty);
  for (const name of Object.keys(SCENES).sort()) {{
    const opt = document.createElement("option");
    opt.value = name; opt.textContent = name;
    select.appendChild(opt);
  }}
}}

function setPane(side, name) {{
  const iframe = document.getElementById("iframe-" + side);
  const empty = document.getElementById("empty-" + side);
  const label = document.getElementById("label-" + side);
  if (!name || !SCENES[name]) {{
    iframe.style.display = "none";
    empty.style.display = "flex";
    empty.textContent = "pick a scene";
    label.textContent = "—";
    return;
  }}
  const url = viewerUrl(SCENES[name]);
  if (!url) {{
    empty.style.display = "flex";
    empty.textContent = "scene has no .splat/.ply";
    iframe.style.display = "none";
    label.textContent = name;
    return;
  }}
  iframe.src = url;
  iframe.style.display = "block";
  empty.style.display = "none";
  label.textContent = name;
}}

function syncQuery() {{
  const p = new URLSearchParams(location.search);
  const l = document.getElementById("pick-left").value;
  const r = document.getElementById("pick-right").value;
  if (l) p.set("left", l); else p.delete("left");
  if (r) p.set("right", r); else p.delete("right");
  history.replaceState(null, "", "?" + p.toString());
}}

const leftSel = document.getElementById("pick-left");
const rightSel = document.getElementById("pick-right");
populate(leftSel); populate(rightSel);

const q = new URLSearchParams(location.search);
const leftInit = q.get("left") || "";
const rightInit = q.get("right") || "";
if (leftInit && SCENES[leftInit]) leftSel.value = leftInit;
if (rightInit && SCENES[rightInit]) rightSel.value = rightInit;
setPane("left", leftSel.value);
setPane("right", rightSel.value);

leftSel.addEventListener("change", () => {{ setPane("left", leftSel.value); syncQuery(); }});
rightSel.addEventListener("change", () => {{ setPane("right", rightSel.value); syncQuery(); }});

// -------- Camera sync --------
// When the checkbox is on, each `smw:camera` message from the left iframe
// is forwarded to the right iframe as an `smw:setCamera` command. The
// viewer publishes at ~25 Hz already, so no extra throttle here.
// One-way (left → right) is intentional: two-way ping-pongs on every
// frame and both viewers fight each other over pitch clamps.
const syncBox = document.getElementById("sync-cam");
const q0 = new URLSearchParams(location.search);
if (q0.get("sync") === "1") syncBox.checked = true;
syncBox.addEventListener("change", () => {{
  const p = new URLSearchParams(location.search);
  if (syncBox.checked) p.set("sync", "1"); else p.delete("sync");
  history.replaceState(null, "", "?" + p.toString());
}});
window.addEventListener("message", (e) => {{
  if (!syncBox.checked) return;
  const d = e.data;
  if (!d || d.type !== "smw:camera") return;
  const leftIframe = document.getElementById("iframe-left");
  if (e.source !== leftIframe.contentWindow) return;   // only mirror from left
  const rightIframe = document.getElementById("iframe-right");
  if (!rightIframe.contentWindow) return;
  rightIframe.contentWindow.postMessage({{
    type: "smw:setCamera",
    pos: d.pos, yaw: d.yaw, pitch: d.pitch,
  }}, "*");
}});

document.getElementById("status").textContent = MANIFEST.n_scenes + " scenes available";
</script>
</body>
</html>
"""


def render_compare_html(cards: List[SceneCard], manifest: dict, title: str) -> str:
    """Inline the (compact) manifest so the page works without a manifest fetch."""
    # Slim manifest to what compare.html actually needs
    slim = {
        "project_root": manifest.get("project_root"),
        "n_scenes": manifest.get("n_scenes"),
        "scenes": [
            {"name": c.name, "splat_rel": c.splat_rel, "ply_rel": c.ply_rel}
            for c in cards
        ],
    }
    return _COMPARE_HTML_TEMPLATE.format(
        title=html.escape(title),
        manifest_json=json.dumps(slim),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_gallery(outputs_dir: str,
                  gallery_dir: str,
                  project_root: str,
                  title: str = "StyleMorphWorld Gallery",
                  sub: str = "",
                  ply_name: str = "gaussians_scene.ply",
                  history_dir: Optional[str] = None,
                  baseline_path: Optional[str] = None) -> dict:
    """Scan → render index.html + manifest.json under gallery_dir. Returns manifest dict.

    ``history_dir`` / ``baseline_path`` (Build25): if given, we load baseline
    history and render per-metric sparklines on each card. Passing None for
    either / both silently disables sparklines (cards still render everything
    else). CLI ``--no-history`` maps to both being None.
    """
    outputs_p = Path(outputs_dir).resolve()
    gallery_p = Path(gallery_dir).resolve()
    root_p = Path(project_root).resolve()
    gallery_p.mkdir(parents=True, exist_ok=True)

    history = None
    if history_dir is not None or baseline_path is not None:
        # Load lazily so gallery build stays cheap when history is off.
        from core.baseline_history import load_history
        try:
            history = load_history(history_dir or "", baseline_path)
        except Exception as e:  # noqa: BLE001
            # Baseline loading is best-effort — a corrupt archive shouldn't
            # break the gallery. Surface a warning and keep going without
            # sparklines. Individual malformed files are already handled by
            # baseline_history's own try/except, so this catches truly
            # unexpected shapes.
            print(f"[gallery] warn: could not load baseline history: {e}")
            history = None

    cards = discover_scenes(outputs_p, gallery_p,
                            ply_name=ply_name, history=history)
    if not sub:
        sub = f"outputs: {outputs_p}  ·  {len(cards)} scene(s)"

    # Build26: roll up gate + baseline verdicts across every card so the header
    # can render a "5 pass · 1 warn" banner. Lazy import — same reason as
    # baseline_history above (keeps `scripts.build_gallery` importable without
    # the core.health_summary module in odd test envs).
    from core.health_summary import summarize_manifest
    summary = summarize_manifest([asdict(c) for c in cards])

    html_str = render_html(cards, gallery_p, root_p, title=title, sub=sub,
                           summary=summary)
    (gallery_p / "index.html").write_text(html_str, encoding="utf-8")

    manifest = {
        "outputs_dir": str(outputs_p),
        "project_root": str(root_p),
        "n_scenes": len(cards),
        "summary": summary,
        "scenes": [asdict(c) for c in cards],
    }
    (gallery_p / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    compare_str = render_compare_html(cards, manifest, title=title)
    (gallery_p / "compare.html").write_text(compare_str, encoding="utf-8")
    print(f"[gallery] wrote {gallery_p/'index.html'}  ({len(cards)} scenes)")
    print(f"[gallery] wrote {gallery_p/'compare.html'}")
    return manifest


def main() -> None:
    default_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", default=str(default_root / "outputs"),
                   help="root to scan for scenes")
    p.add_argument("--out", default=str(default_root / "outputs" / "gallery"),
                   help="output directory for gallery/index.html + manifest.json")
    p.add_argument("--project-root", default=str(default_root),
                   help="project root that viewer/serve.py serves at /")
    p.add_argument("--title", default="StyleMorphWorld Gallery")
    p.add_argument("--sub", default="")
    p.add_argument("--ply-name", default="gaussians_scene.ply")
    # Build25 — baseline history sparklines
    p.add_argument("--history-dir",
                   default=str(default_root / "configs" / "baseline_history"),
                   help="dir of archived baseline snapshots "
                        "(update_baseline.py --archive writes here). "
                        "Used to draw per-metric sparklines on cards.")
    p.add_argument("--baseline-path",
                   default=str(default_root / "configs" / "quality_baselines.json"),
                   help="current baseline file appended after archives.")
    p.add_argument("--no-history", action="store_true",
                   help="disable baseline sparklines (skip history load)")
    args = p.parse_args()
    hdir = None if args.no_history else args.history_dir
    bpath = None if args.no_history else args.baseline_path
    build_gallery(args.outputs, args.out, args.project_root,
                  title=args.title, sub=args.sub, ply_name=args.ply_name,
                  history_dir=hdir, baseline_path=bpath)


if __name__ == "__main__":
    main()
