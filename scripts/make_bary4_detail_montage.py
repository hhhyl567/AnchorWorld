#!/usr/bin/env python
"""Close-up top / oblique montages for the bary4 blend vs OT runs.

Full-scene previews are 800px. These crops re-render the same PLY with a
tighter camera so building blocks, seams and ground texture stay readable.
All four methods share one camera per region.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/root/gpufree-data/StyleMorphWorld")
sys.path.insert(0, str(ROOT))
from scripts.render_tile_previews import load_ply_gs, make_views, render_gs  # noqa: E402

OUT_DIR = ROOT / "outputs" / "bary4_experiment" / "details"
FONT_PATH = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"

RUNS = [
    ("aw_bary4_blend_current_seed2025", "Blend"),
    ("aw_bary4_ot_l0_seed2025", "OT λ=0"),
    ("aw_bary4_ot_l025_seed2025", "OT λ=0.25"),
    ("aw_bary4_ot_l1_seed2025", "OT λ=1"),
]

# World x/z boxes. Image left = −x, image top = −z (world_y_up top camera).
# Width ~0.96, about 3× the full-scene framing.
ROIS = [
    ("city", "城市建筑", -0.33, 0.63, -0.53, 0.43),
    ("city_desert", "城–沙交界", 0.57, 1.53, -0.53, 0.43),
    ("desert", "沙漠地表", 1.52, 2.48, -0.68, 0.28),
    ("city_forest", "城–林过渡", -0.33, 0.63, -1.53, -0.57),
    ("center", "中心过渡", 0.62, 1.58, -1.58, -0.62),
    ("village", "村庄", 1.42, 2.48, -2.48, -1.42),
]

RES = 720
Y0, Y1 = -0.12, 0.10
VIEWS = ("top", "oblique")


def font(sz: int):
    try:
        return ImageFont.truetype(FONT_PATH, sz)
    except Exception:
        return ImageFont.load_default()


# Tuned on the 5×5 tile_span=1 lattice (x ∈ [-0.5, 2.5], z ∈ [-2.5, 0.5]).
REF_XZ = (-0.50, 2.50, -2.50, 0.50)


def fit_rois(xyz: np.ndarray):
    """Keep the tuned boxes when the cloud fills that lattice; otherwise scale them."""
    x0, x1 = float(xyz[:, 0].min()), float(xyz[:, 0].max())
    z0, z1 = float(xyz[:, 2].min()), float(xyz[:, 2].max())
    rx0, rx1, rz0, rz1 = REF_XZ
    covers = x0 <= rx0 + 0.35 and x1 >= rx1 - 0.35 and z0 <= rz0 + 0.35 and z1 >= rz1 - 0.35
    if covers or (x1 - x0) < 1e-3 or (z1 - z0) < 1e-3:
        return list(ROIS)
    fitted = []
    for key, label, a, b, c, d in ROIS:
        u0, u1 = (a - rx0) / (rx1 - rx0), (b - rx0) / (rx1 - rx0)
        v0, v1 = (c - rz0) / (rz1 - rz0), (d - rz0) / (rz1 - rz0)
        fitted.append((
            key, label,
            x0 + u0 * (x1 - x0), x0 + u1 * (x1 - x0),
            z0 + v0 * (z1 - z0), z0 + v1 * (z1 - z0),
        ))
    return fitted


def y_band(xyz: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(xyz[:, 1], [1, 99])
    return float(lo) - 0.02, float(hi) + 0.02


def render_roi(gs, roi, view: str, y0: float = Y0, y1: float = Y1) -> np.ndarray:
    _key, _label, x0, x1, z0, z1 = roi
    bbox_min = np.array([x0, y0, z0], dtype=np.float32)
    bbox_max = np.array([x1, y1, z1], dtype=np.float32)
    cam = make_views(bbox_min, bbox_max, RES, RES, [view], world_y_up=True)[view]
    return render_gs(gs, cam, kernel_size=0.1)


def montage(images: dict[tuple[str, str], np.ndarray], view: str) -> Image.Image:
    cell = 460
    cap_h = 36
    row_w = 168
    header_h = 78
    cols = len(RUNS)
    rows = len(ROIS)
    W = row_w + cols * cell
    H = header_h + rows * (cell + cap_h)
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    f_title = font(28)
    f_head = font(22)
    f_row = font(20)
    title = "俯视近景" if view == "top" else "斜视近景"
    draw.text((16, 16), f"bary4 seed2025 · {title} · 同一相机", fill="black", font=f_title)
    draw.text((16, 48), "看建筑块、交界和地表纹理。列顺序与整图对照一致。", fill=(80, 80, 80), font=font(16))
    for c, (_run, label) in enumerate(RUNS):
        x = row_w + c * cell + cell // 2
        draw.text((x, header_h - 8), label, fill="black", font=f_head, anchor="ms")
    for r, (key, label, *_box) in enumerate(ROIS):
        y0 = header_h + r * (cell + cap_h)
        draw.rectangle([0, y0, row_w, y0 + cell + cap_h], fill=(245, 245, 248))
        draw.text((row_w // 2, y0 + (cell + cap_h) // 2), label, fill="black", font=f_row, anchor="mm")
        draw.line([0, y0, W, y0], fill=(210, 210, 210), width=1)
        for c, (run, _label) in enumerate(RUNS):
            im = Image.fromarray(images[(run, key)]).resize((cell - 8, cell - 8), Image.LANCZOS)
            canvas.paste(im, (row_w + c * cell + 4, y0 + cap_h // 2))
    return canvas


def render_run(run: Path) -> Path:
    """Write close-ups into ``<run>/previews_detail/`` for the Lab."""
    ply = run / "gaussians_scene.ply"
    if not ply.is_file():
        raise FileNotFoundError(ply)
    out = run / "previews_detail"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[detail] {run.name}", flush=True)
    gs = load_ply_gs(str(ply))
    xyz = gs["xyz"].detach().cpu().numpy()
    rois = fit_rois(xyz)
    y0, y1 = y_band(xyz)
    for roi in rois:
        key, label, *_box = roi
        for view in VIEWS:
            img = render_roi(gs, roi, view, y0=y0, y1=y1)
            path = out / f"{key}_{view}.png"
            Image.fromarray(img).save(path)
            print(f"[detail] {label} {view} → {path.relative_to(run)}", flush=True)
    index = index_sheet(gs, rois)
    index.save(out / "index.jpg", quality=90)
    manifest = {
        "regions": [{"id": key, "label": label} for key, label, *_box in rois],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    del gs
    torch.cuda.empty_cache()
    return out


def index_sheet(gs, rois=None) -> Image.Image:
    """Full top view with the crop boxes drawn in the same camera."""
    xyz = gs["xyz"].detach().cpu().numpy()
    bbox_min = xyz.min(0)
    bbox_max = xyz.max(0)
    cam = make_views(bbox_min, bbox_max, 900, 900, ["top"], world_y_up=True)["top"]
    img = Image.fromarray(render_gs(gs, cam, kernel_size=0.1))
    draw = ImageDraw.Draw(img)
    # Project xz corners with the same OpenCV camera used by the rasterizer.
    Vt = cam["world_view_transform"].numpy()  # column-major of ext → ext is Vt.T
    ext = Vt.T
    fov_y = cam["fov_y_rad"]
    fov_x = cam["fov_x_rad"]
    colors = [
        (220, 40, 40),
        (230, 120, 20),
        (180, 140, 20),
        (20, 140, 60),
        (20, 90, 180),
        (120, 40, 160),
    ]
    f = font(22)

    def project(x, y, z):
        p = ext @ np.array([x, y, z, 1.0], dtype=np.float32)
        if p[2] <= 1e-4:
            return None
        u = 0.5 + (p[0] / p[2]) * (0.5 / np.tan(fov_x * 0.5))
        v = 0.5 + (p[1] / p[2]) * (0.5 / np.tan(fov_y * 0.5))
        return u * 900, v * 900

    rois = rois or ROIS
    y_mid = 0.5 * (Y0 + Y1)
    for (key, label, x0, x1, z0, z1), col in zip(rois, colors):
        corners = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
        pts = [project(x, y_mid, z) for x, z in corners]
        if any(p is None for p in pts):
            continue
        poly = [(int(u), int(v)) for u, v in pts]
        draw.line(poly + [poly[0]], fill=col, width=4)
        draw.text((poly[0][0] + 6, poly[0][1] + 6), label, fill=col, font=f)
    return img


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_view: dict[str, dict[tuple[str, str], np.ndarray]] = {v: {} for v in VIEWS}
    index_gs = None
    for run, label in RUNS:
        ply = ROOT / "outputs" / run / "gaussians_scene.ply"
        print(f"[detail] load {label} {ply}", flush=True)
        gs = load_ply_gs(str(ply))
        if index_gs is None:
            index_gs = gs
        for roi in ROIS:
            key = roi[0]
            for view in VIEWS:
                img = render_roi(gs, roi, view)
                by_view[view][(run, key)] = img
                path = OUT_DIR / f"{run}__{key}_{view}.png"
                Image.fromarray(img).save(path)
                print(f"[detail] {label} {roi[1]} {view} → {path.name}", flush=True)
        if index_gs is not gs:
            del gs
            torch.cuda.empty_cache()
    for view in VIEWS:
        sheet = montage(by_view[view], view)
        dest = ROOT / "outputs" / "bary4_experiment" / f"comparison_details_{view}.jpg"
        sheet.save(dest, quality=90)
        print(f"[detail] montage {dest} {sheet.size}", flush=True)
    index = index_sheet(index_gs)
    index_path = ROOT / "outputs" / "bary4_experiment" / "comparison_details_index.jpg"
    index.save(index_path, quality=90)
    print(f"[detail] index {index_path} {index.size}", flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[], help="run name or path; writes previews_detail/")
    args = ap.parse_args()
    if args.run:
        for raw in args.run:
            path = Path(raw)
            if not path.is_dir():
                path = ROOT / "outputs" / raw
            render_run(path)
    else:
        main()
