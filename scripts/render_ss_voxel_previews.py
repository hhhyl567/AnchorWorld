"""
render_ss_voxel_previews.py —— SS 结构预览（与 Gaussian 同坐标系、同拼法）。

关键：旧版在「体素索引空间」里画高度图，看起来像一条条横带；
彩色 Gaussian 已经按 6×6 窗格拼到场景坐标。两边对不齐，没法对照。

做法：把 world_coords 按 decode 同一规则映到场景坐标，再用同一套相机渲白膜。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.render_tile_previews import (  # noqa: E402
    DEFAULT_VIEWS as GS_DEFAULT_VIEWS,
    SH_C0,
    make_views,
    render_gs,
)

# Same 9 views as Gaussian color previews
DEFAULT_VIEWS = tuple(
    v.strip() for v in GS_DEFAULT_VIEWS.split(",") if v.strip()
) or (
    "top",
    "high",
    "oblique",
    "oblique2",
    "low",
    "side",
    "side_neg",
    "front",
    "back",
)


def _parse_views(views: str | list[str] | tuple[str, ...]) -> list[str]:
    if isinstance(views, str):
        items = views.split(",")
    else:
        items = list(views)
    return [str(v).strip() for v in items if str(v).strip()]


def _font(size: int = 16) -> ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def load_coords(path: Path) -> np.ndarray:
    t = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(t, torch.Tensor) or t.ndim != 2 or t.shape[1] < 4:
        raise ValueError(f"bad coords in {path}")
    return t[:, 1:4].detach().cpu().numpy().astype(np.float32)


def _load_plan(run_dir: Path) -> dict:
    p = run_dir / "debug" / "anchorworld_plan.json"
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _load_meta(run_dir: Path) -> dict:
    for name in ("gaussians_scene_meta.json",):
        p = run_dir / name
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
    return {}


def coords_to_scene_xyz(
    xyz_vox: np.ndarray,
    windows: list[dict],
    *,
    window_size: int = 64,
    tile_span: float = 1.0,
    overlap_ratio: float = 0.5,
    flip_y: bool = True,
) -> np.ndarray:
    """Map voxel indices → same scene XYZ as decode_slat window placement.

    Voxel ground plane is (x, y), voxel z is vertical. Gaussian save_ply applies
    model (x, y, z) → PLY (x, -z, y); window placement then offsets:
      local = (vox - origin) / size - 0.5   # ≈ TRELLIS local cube
      scene_x =  local_x * tile_span + ix * stride
      scene_y =  local_z * tile_span * y_sign   (voxel z = vertical)
      scene_z = -local_y * tile_span - iy * stride
    Ownership: nearest window center on the voxel (x, y) plane.
    """
    if not windows:
        raise ValueError("no windows in plan")
    stride = float(tile_span) * (1.0 - float(overlap_ratio))
    y_sign = -1.0 if flip_y else 1.0
    size = float(window_size)

    origins = []
    centers = []
    grid_xy = []
    for w in windows:
        o = w["origin"]
        origins.append((float(o[0]), float(o[1]), float(o[2])))
        c = w.get("center")
        if c is None:
            c = (o[0] + size * 0.5, o[1] + size * 0.5, o[2] + size * 0.5)
        centers.append((float(c[0]), float(c[1]), float(c[2])))
        gi = w.get("grid_index")
        if gi is None:
            gi = (int(o[0] // (size * (1.0 - overlap_ratio))), int(o[1] // (size * (1.0 - overlap_ratio))), 0)
        grid_xy.append((int(gi[0]), int(gi[1])))
    origins_a = np.asarray(origins, dtype=np.float32)  # [W,3]
    centers_a = np.asarray(centers, dtype=np.float32)
    grid_a = np.asarray(grid_xy, dtype=np.int32)  # [W,2]

    # Voronoi on the voxel ground plane (x, y) — cheap & matches tile grid
    n = xyz_vox.shape[0]
    owner = np.empty(n, dtype=np.int32)
    chunk = 200_000
    cxy = centers_a[:, [0, 1]]  # [W,2]
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        pts = xyz_vox[s:e][:, [0, 1]]  # [M,2]
        d2 = ((pts[:, None, :] - cxy[None, :, :]) ** 2).sum(-1)
        owner[s:e] = d2.argmin(axis=1)

    o = origins_a[owner]  # [N,3]
    local = (xyz_vox - o) / size - 0.5  # [N,3] in ≈[-0.5,0.5]
    ix = grid_a[owner, 0].astype(np.float32)
    iy = grid_a[owner, 1].astype(np.float32)
    scene = np.empty_like(local)
    scene[:, 0] = local[:, 0] * tile_span + ix * stride
    scene[:, 1] = local[:, 2] * tile_span * y_sign
    scene[:, 2] = -local[:, 1] * tile_span - iy * stride
    return scene.astype(np.float32)


def _surface_mask_scene(xyz_vox: np.ndarray, sx: int, sy: int, sz: int) -> np.ndarray:
    """Boolean mask over input voxels: keep 6-neighbor surface only."""
    vol = np.zeros((sx + 2, sy + 2, sz + 2), dtype=np.bool_)
    x = xyz_vox[:, 0].astype(np.int32)
    y = xyz_vox[:, 1].astype(np.int32)
    z = xyz_vox[:, 2].astype(np.int32)
    m = (x >= 0) & (y >= 0) & (z >= 0) & (x < sx) & (y < sy) & (z < sz)
    x, y, z = x[m], y[m], z[m]
    vol[x + 1, y + 1, z + 1] = True
    surf = (
        (~vol[x, y + 1, z + 1])
        | (~vol[x + 2, y + 1, z + 1])
        | (~vol[x + 1, y, z + 1])
        | (~vol[x + 1, y + 2, z + 1])
        | (~vol[x + 1, y + 1, z])
        | (~vol[x + 1, y + 1, z + 2])
    )
    out = np.zeros(xyz_vox.shape[0], dtype=np.bool_)
    idx = np.flatnonzero(m)
    out[idx[surf]] = True
    return out


def scene_to_white_gs(scene_xyz: np.ndarray, device: str = "cuda") -> dict:
    """Tiny opaque light-gray Gaussians at scene coords — same renderer as color previews."""
    n = scene_xyz.shape[0]
    max_n = 500_000
    if n > max_n:
        sel = np.linspace(0, n - 1, max_n).astype(np.int64)
        scene_xyz = scene_xyz[sel]
        n = scene_xyz.shape[0]

    xyz = torch.from_numpy(scene_xyz).to(device=device, dtype=torch.float32)
    # One voxel ≈ tile_span/64; slightly larger so shell reads clearly
    log_s = math.log(0.018)
    scales = torch.full((n, 3), log_s, device=device, dtype=torch.float32)
    rots = torch.zeros((n, 4), device=device, dtype=torch.float32)
    rots[:, 0] = 1.0
    opacity = torch.full((n,), 6.0, device=device, dtype=torch.float32)
    # Soft white (SH0)
    rgb = 0.92
    f_dc = torch.full((n, 3), (rgb - 0.5) / SH_C0, device=device, dtype=torch.float32)
    return {
        "xyz": xyz,
        "scales": scales,
        "rotations": rots,
        "opacity_logit": opacity,
        "f_dc": f_dc,
    }


def _banner(img: Image.Image, lines: list[str]) -> Image.Image:
    pad = 26 + 17 * len(lines)
    out = Image.new("RGB", (img.width, img.height + pad), (16, 16, 18))
    out.paste(img, (0, pad))
    draw = ImageDraw.Draw(out)
    font = _font(15)
    y = 6
    for line in lines:
        draw.text((10, y), line, fill=(210, 210, 215), font=font)
        y += 17
    return out


def render_run(
    run_dir: Path,
    *,
    views: list[str] | None = None,
    res: int = 800,
    out_dir: Path | None = None,
    device: str = "cuda",
) -> list[Path]:
    coords_path = run_dir / "cache" / "world_coords.pt"
    if not coords_path.is_file():
        raise FileNotFoundError(f"missing {coords_path}")
    out = out_dir or (run_dir / "previews_ss")
    out.mkdir(parents=True, exist_ok=True)
    views = views or list(DEFAULT_VIEWS)

    plan = _load_plan(run_dir)
    meta = _load_meta(run_dir)
    windows = plan.get("windows") or []
    if not windows:
        raise RuntimeError(f"no windows in {run_dir}/debug/anchorworld_plan.json")

    tile_span = float(meta.get("tile_span", 1.0))
    # meta.stride is already tile_span*(1-overlap); recover overlap if possible
    overlap_ratio = 0.5
    if "stride" in meta and tile_span > 0:
        # stride_meta = tile_span * (1-overlap) → overlap = 1 - stride/tile_span
        try:
            overlap_ratio = 1.0 - float(meta["stride"]) / tile_span
            overlap_ratio = float(np.clip(overlap_ratio, 0.0, 0.95))
        except (TypeError, ValueError, ZeroDivisionError):
            overlap_ratio = 0.5
    flip_y = bool(meta.get("flip_y", True))
    win_size = int(windows[0].get("size") or 64)
    if "size" not in windows[0]:
        # origin-based default
        win_size = 64

    xyz_vox = load_coords(coords_path)
    ws = plan.get("world_size") or meta.get("world_voxel") or [
        int(xyz_vox[:, 0].max()) + 1,
        int(xyz_vox[:, 1].max()) + 1,
        int(xyz_vox[:, 2].max()) + 1,
    ]
    sx, sy, sz = int(ws[0]), int(ws[1]), int(ws[2])

    # Surface only → cleaner white shell (still same scene layout)
    surf = _surface_mask_scene(xyz_vox, sx, sy, sz)
    xyz_use = xyz_vox[surf] if surf.any() else xyz_vox
    scene = coords_to_scene_xyz(
        xyz_use,
        windows,
        window_size=win_size,
        tile_span=tile_span,
        overlap_ratio=overlap_ratio,
        flip_y=flip_y,
    )
    print(
        f"  vox={xyz_vox.shape[0]:,}  surface={xyz_use.shape[0]:,}  "
        f"scene bbox=[{scene.min(0).round(3)}]..[{scene.max(0).round(3)}]  "
        f"tile_span={tile_span} overlap={overlap_ratio:.2f} flip_y={flip_y}"
    )

    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
        print("  [warn] CUDA unavailable, falling back to CPU (slow)")

    gs = scene_to_white_gs(scene, device=device if device != "cpu" else "cuda")
    # If CPU requested / no cuda, use numpy orthographic fallback
    use_dgr = torch.cuda.is_available() and device.startswith("cuda")

    bbox_min = scene.min(0)
    bbox_max = scene.max(0)
    # Match Gaussian framing: use same bbox padding as color if ply exists
    ply = run_dir / "gaussians_scene.ply"
    if ply.is_file():
        try:
            from plyfile import PlyData

            v = PlyData.read(str(ply))["vertex"]
            gxyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
            # subsample for bbox
            if gxyz.shape[0] > 200_000:
                gxyz = gxyz[:: max(1, gxyz.shape[0] // 150_000)]
            bbox_min = gxyz.min(0)
            bbox_max = gxyz.max(0)
            print(f"  camera framed to Gaussian bbox [{bbox_min}]..[{bbox_max}]")
        except Exception as e:  # noqa: BLE001
            print(f"  [warn] ply bbox failed ({e}), use SS scene bbox")

    cams = make_views(bbox_min, bbox_max, res, res, views, world_y_up=True)
    written: list[Path] = []

    if use_dgr:
        for name, cam in cams.items():
            rgb = render_gs(gs, cam, bg=(1.0, 1.0, 1.0), kernel_size=0.1)
            # Same canvas size as Gaussian previews (no banner) for side-by-side compare
            fp = out / f"ss_{name}.png"
            Image.fromarray(rgb).save(fp)
            written.append(fp)
            print(f"  → {fp}")
    else:
        raise RuntimeError("CUDA required for SS scene-matched previews")

    # free
    del gs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=str, default="")
    ap.add_argument("--coords", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--res", type=int, default=800)
    ap.add_argument("--views", type=str, default=",".join(DEFAULT_VIEWS))
    ap.add_argument("--point_r", type=int, default=1)  # API compat
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()
    views = _parse_views(args.views)

    if args.run:
        run = Path(args.run)
        if not run.is_absolute():
            run = _ROOT / run
        if not run.is_dir():
            alt = _ROOT / "outputs" / args.run
            if alt.is_dir():
                run = alt
        out = Path(args.out) if args.out else None
        if out is not None and not out.is_absolute():
            out = _ROOT / out
        render_run(run, views=views, res=args.res, out_dir=out, device=args.device)
        return

    if not args.coords:
        ap.error("need --run or --coords")
    coords = Path(args.coords)
    if not coords.is_absolute():
        coords = _ROOT / coords
    out = Path(args.out) if args.out else coords.parent.parent / "previews_ss"
    if not out.is_absolute():
        out = _ROOT / out
    render_run(coords.parent.parent, views=views, res=args.res, out_dir=out, device=args.device)


if __name__ == "__main__":
    main()
