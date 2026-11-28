#!/usr/bin/env python
"""Overlay red boxes on top/oblique/side previews at anchor window boards.

Writes ``previews_anchors/gaussians_scene_{top,oblique,side}.png``.
Original ``previews/`` files are left untouched.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.render_tile_previews import (  # noqa: E402
    load_ply_gs,
    make_views,
    render_gs,
)


def _load_anchors(run: Path) -> list[tuple[str, int, int]]:
    cfg = json.loads((run / "config.json").read_text())
    out = []
    for a in cfg.get("anchors") or []:
        pos = a.get("position")
        if not pos or len(pos) < 2:
            continue
        out.append((str(a["id"]), int(pos[0]), int(pos[1])))
    return out


def _board_aabb(
    ix: int,
    iy: int,
    *,
    stride: float,
    tile_span: float,
    y_lo: float,
    y_hi: float,
) -> np.ndarray:
    """Return 8 corners [8,3] of the *window* footprint (not exclusive half-cell).

    Anchor one-hot / cond applies to the full window of size ``tile_span``,
    centered at the decode placement ``(ix*stride, -iy*stride)``. Using the
    smaller exclusive ``stride`` cell made boxes look inset from the biome
    corners.
    """
    half = 0.5 * float(tile_span)
    cx = float(ix) * stride
    cz = -float(iy) * stride
    inset = 0.02 * float(tile_span)
    x0, x1 = cx - half + inset, cx + half - inset
    z0, z1 = cz - half + inset, cz + half - inset
    ys = [y_lo, y_hi]
    corners = []
    for y in ys:
        for x in (x0, x1):
            for z in (z0, z1):
                corners.append([x, y, z])
    return np.asarray(corners, dtype=np.float64)


def _project(xyz: np.ndarray, cam: dict) -> np.ndarray:
    """Project world points → pixel (u,v). Returns [N,2], NaN if behind camera."""
    P = cam["full_proj_transform"].cpu().numpy().astype(np.float64)  # column-major stored as .T
    W = int(cam["image_width"])
    H = int(cam["image_height"])
    n = xyz.shape[0]
    homo = np.concatenate([xyz, np.ones((n, 1), dtype=np.float64)], axis=1)
    clip = homo @ P  # because P is already transposed (p @ M.T == M @ p)
    w = clip[:, 3:4]
    ndc = clip[:, :3] / np.maximum(np.abs(w), 1e-8) * np.sign(w)
    # NDC [-1,1] → pixel; OpenCV y-down matches image rows
    u = (ndc[:, 0] * 0.5 + 0.5) * W
    v = (ndc[:, 1] * 0.5 + 0.5) * H
    behind = w[:, 0] <= 1e-6
    out = np.stack([u, v], axis=1)
    out[behind] = np.nan
    return out


def _draw_boxes(
    img: np.ndarray,
    boxes_uv: list[tuple[str, np.ndarray]],
    *,
    color=(220, 30, 30),
    width: int = 3,
) -> Image.Image:
    im = Image.fromarray(img.copy())
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 16)
    except Exception:
        font = ImageFont.load_default()
    H, W = img.shape[:2]
    for aid, uv in boxes_uv:
        good = uv[~np.isnan(uv).any(axis=1)]
        if good.shape[0] < 2:
            continue
        x0 = float(np.clip(good[:, 0].min(), 0, W - 1))
        x1 = float(np.clip(good[:, 0].max(), 0, W - 1))
        y0 = float(np.clip(good[:, 1].min(), 0, H - 1))
        y1 = float(np.clip(good[:, 1].max(), 0, H - 1))
        if x1 - x0 < 4:
            x1 = min(W - 1, x0 + 4)
        if y1 - y0 < 4:
            y1 = min(H - 1, y0 + 4)
        for t in range(width):
            draw.rectangle([x0 - t, y0 - t, x1 + t, y1 + t], outline=color)
        label = aid
        # Prefer short label
        if len(label) > 18:
            label = label[:16] + "…"
        tw = draw.textlength(label, font=font) if hasattr(draw, "textlength") else 8 * len(label)
        tx = max(0, min(x0, W - tw - 4))
        ty = max(0, y0 - 18)
        draw.rectangle([tx, ty, tx + tw + 4, ty + 16], fill=(220, 30, 30))
        draw.text((tx + 2, ty), label, fill=(255, 255, 255), font=font)
    return im


def overlay_run(
    run_dir: str | Path,
    *,
    views: str = "top,oblique,side",
    res: int = 800,
    world_y_up: bool = True,
    force_rerender: bool = False,
) -> dict:
    run = Path(run_dir)
    ply = run / "gaussians_scene.ply"
    if not ply.is_file():
        return {"ok": False, "error": f"missing {ply}"}
    anchors = _load_anchors(run)
    if not anchors:
        return {"ok": False, "error": "no anchors in config.json"}

    meta = {}
    meta_path = run / "gaussians_scene_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
    stride = float(meta.get("stride", 0.5))
    tile_span = float(meta.get("tile_span", 1.0))

    if isinstance(views, str):
        view_names = [v.strip() for v in views.split(",") if v.strip()]
    else:
        view_names = [str(v).strip() for v in views if str(v).strip()]
    out_dir = run / "previews_anchors"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Prefer reusing existing RGB previews; fall back to re-render.
    gs = None
    xyz = None
    cams = None
    bbox_min = bbox_max = None

    def _ensure_cam_and_xyz():
        nonlocal gs, xyz, cams, bbox_min, bbox_max
        if xyz is not None:
            return
        gs = load_ply_gs(str(ply))
        xyz = gs["xyz"].cpu().numpy()
        bbox_min = xyz.min(0)
        bbox_max = xyz.max(0)
        cams = make_views(bbox_min, bbox_max, res, res, view_names, world_y_up=world_y_up)

    saved = []
    for vname in view_names:
        src = run / "previews" / f"gaussians_scene_{vname}.png"
        if force_rerender or not src.is_file():
            _ensure_cam_and_xyz()
            assert gs is not None and cams is not None
            img = render_gs(gs, cams[vname])
        else:
            img = np.asarray(Image.open(src).convert("RGB"))
            _ensure_cam_and_xyz()

        assert cams is not None and xyz is not None and bbox_min is not None and bbox_max is not None
        # Vertical extent for the box: use content band, but not full sky
        y_lo = float(np.quantile(xyz[:, 1], 0.05))
        y_hi = float(np.quantile(xyz[:, 1], 0.85))
        if y_hi - y_lo < 0.02:
            y_hi = y_lo + 0.05

        boxes_uv = []
        for aid, ix, iy in anchors:
            corners = _board_aabb(
                ix, iy, stride=stride, tile_span=tile_span, y_lo=y_lo, y_hi=y_hi
            )
            uv = _project(corners, cams[vname])
            boxes_uv.append((aid, uv))

        out_im = _draw_boxes(img, boxes_uv)
        out_path = out_dir / f"gaussians_scene_{vname}.png"
        out_im.save(out_path)
        saved.append(str(out_path))
        print(f"[anchors] {vname} → {out_path}")

    return {"ok": True, "saved": saved, "anchors": [a[0] for a in anchors]}


def main(
    run: str,
    views: str = "top,oblique,side",
    res: int = 800,
    world_y_up: bool = True,
) -> None:
    result = overlay_run(run, views=views, res=res, world_y_up=world_y_up)
    if not result.get("ok"):
        raise SystemExit(result.get("error") or "failed")
    print("[anchors] done:", ", ".join(result["anchors"]))


if __name__ == "__main__":
    import fire

    fire.Fire(main)
