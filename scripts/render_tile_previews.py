"""
render_tile_previews.py —— 从 3DGS .ply 出 top / oblique / side 三视图 PNG。

用途：无 X display / SSH 环境下人眼检视 build_world 输出的场景质量。
渲染引擎：diff-gaussian-rasterization (mip-splatting fork，Build6/7 装的那个)。

用法：
    python scripts/render_tile_previews.py \\
        --ply outputs/3x3_images/gaussians_scene.ply \\
        --out outputs/3x3_images/previews \\
        [--res 800] [--views top,oblique,side]

也可以对某个 tile 目录批量：
    python scripts/render_tile_previews.py --tiles-dir outputs/3x3_images \\
        --grid 3 3 --out outputs/3x3_images/previews_tiles

约定：
- 场景大致在 x-z 平面（tile grid），y 是垂直方向（TRELLIS 里 y up）
- 'top' 是从 +y 往下看；'side' 是从 +x 沿 -x 看；'oblique' 是 45° 俯视
- 默认 9 视角：top, high, oblique, oblique2, low, side, side_neg, front, back
- 相机看向 scene bounding-box 中心，距离 = 2 * max(bbox)
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData

# 允许项目根 import core._env 触发 sys.path patch（TRELLIS/MorphAny3D）
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
import sys
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from core import _env  # noqa: F401


SH_C0 = 0.28209479177387814

DEFAULT_VIEWS = "top,high,oblique,oblique2,low,side,side_neg,front,back"


def _parse_views(views) -> list[str]:
    """Normalize --views: fire may pass str, tuple, or list depending on the arg form."""
    if isinstance(views, str):
        items = views.split(",")
    else:  # tuple / list
        items = list(views)
    return [str(v).strip() for v in items if str(v).strip()]


def load_ply_gs(ply_path: str, device: str = "cuda"):
    """Load 3DGS .ply into GPU tensors.

    Returns dict of:
        xyz: [N,3] float32
        scales: [N,3] float32 (log)
        rotations: [N,4] float32 (unnormalized quat wxyz)
        opacity_logit: [N] float32 (pre-sigmoid)
        f_dc: [N,3] float32 (SH0 coeffs)
    """
    ply = PlyData.read(ply_path)
    v = ply["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    scales = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32)
    rots = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)
    opacity = np.asarray(v["opacity"]).astype(np.float32)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32)

    return {
        "xyz": torch.from_numpy(xyz).to(device),
        "scales": torch.from_numpy(scales).to(device),
        "rotations": torch.from_numpy(rots).to(device),
        "opacity_logit": torch.from_numpy(opacity).to(device),
        "f_dc": torch.from_numpy(f_dc).to(device),
    }


def _look_at_opencv(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Return OpenCV extrinsics: world→camera, 4x4 row-major.

    Camera space uses +z forward (into scene), +x right, +y down (image conv).
    """
    f = target - eye
    f = f / (np.linalg.norm(f) + 1e-9)  # camera +z (forward)
    r = np.cross(f, up)                  # camera +x (right)
    rn = np.linalg.norm(r)
    if rn < 1e-6:
        # eye ~ colinear with up: swap up
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(up[1]) > 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        r = np.cross(f, up); rn = np.linalg.norm(r)
    r = r / rn
    d = np.cross(f, r)                   # camera +y (down)
    d = d / (np.linalg.norm(d) + 1e-9)

    R = np.stack([r, d, f], axis=0).astype(np.float32)  # rows
    t = -R @ eye.astype(np.float32)
    ext = np.eye(4, dtype=np.float32)
    ext[:3, :3] = R
    ext[:3, 3] = t
    return ext


def _intrinsics_to_projection(fx: float, fy: float, cx: float, cy: float,
                              znear: float, zfar: float) -> np.ndarray:
    """TRELLIS-style OpenCV intrinsics (normalized 0..1) → GL-ish projection matrix.

    Mirrors trellis.renderers.gaussian_render.intrinsics_to_projection.
    """
    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = 2.0 * fx
    P[1, 1] = 2.0 * fy
    P[0, 2] = 2.0 * cx - 1.0
    P[1, 2] = -2.0 * cy + 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = znear * zfar / (znear - zfar)
    P[3, 2] = 1.0
    return P


def make_camera(eye, target, up, image_w, image_h, fov_y_deg=45.0, znear=0.01, zfar=100.0):
    """构造 DGR 需要的 world_view_transform 和 full_proj_transform（column-major，OpenCV 约定）。"""
    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)

    ext = _look_at_opencv(eye, target, up)             # row-major world→cam
    fov_y = math.radians(fov_y_deg)
    aspect = image_w / image_h
    fov_x = 2.0 * math.atan(math.tan(fov_y * 0.5) * aspect)

    # Normalized intrinsics: focal in image-relative units, principal point at 0.5
    fx = 0.5 / math.tan(fov_x * 0.5)
    fy = 0.5 / math.tan(fov_y * 0.5)
    P = _intrinsics_to_projection(fx, fy, 0.5, 0.5, znear, zfar)  # row-major

    # DGR expects column-major → row-major.T
    Vt = torch.from_numpy(ext.T.copy())
    Pt = torch.from_numpy((P @ ext).T.copy())
    return {
        "world_view_transform": Vt,
        "full_proj_transform": Pt,
        "camera_center": torch.from_numpy(eye.copy()),
        "fov_x_rad": fov_x,
        "fov_y_rad": fov_y,
        "image_width": image_w,
        "image_height": image_h,
    }


def render_gs(gs: dict, cam: dict, bg=(1.0, 1.0, 1.0), kernel_size=0.1):
    """Rasterize a single view. Returns [H, W, 3] uint8 numpy."""
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    device = gs["xyz"].device
    W, H = cam["image_width"], cam["image_height"]
    tanfovx = math.tan(cam["fov_x_rad"] * 0.5)
    tanfovy = math.tan(cam["fov_y_rad"] * 0.5)

    bg_t = torch.tensor(bg, dtype=torch.float32, device=device)
    subpixel = torch.zeros((H, W, 2), dtype=torch.float32, device=device)

    settings = GaussianRasterizationSettings(
        image_height=H,
        image_width=W,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        kernel_size=float(kernel_size),
        subpixel_offset=subpixel,
        bg=bg_t,
        scale_modifier=1.0,
        viewmatrix=cam["world_view_transform"].to(device),
        projmatrix=cam["full_proj_transform"].to(device),
        sh_degree=0,
        campos=cam["camera_center"].to(device),
        prefiltered=False,
        debug=False,
    )
    rasterizer = GaussianRasterizer(raster_settings=settings)

    xyz = gs["xyz"]
    N = xyz.shape[0]
    means2D = torch.zeros_like(xyz)

    # Opacity: sigmoid(logit)
    opacity = torch.sigmoid(gs["opacity_logit"]).unsqueeze(-1)  # [N,1]
    # Scales: exp(log-scale)
    scales = torch.exp(gs["scales"])
    rotations = torch.nn.functional.normalize(gs["rotations"], dim=-1)

    # SH0 → RGB
    rgb = gs["f_dc"] * SH_C0 + 0.5
    rgb = torch.clamp(rgb, 0.0, 1.0)

    with torch.no_grad():
        rendered, _ = rasterizer(
            means3D=xyz,
            means2D=means2D,
            shs=None,
            colors_precomp=rgb,
            opacities=opacity,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=None,
        )
    img = rendered.clamp(0, 1).permute(1, 2, 0).cpu().numpy()  # [H,W,3]
    return (img * 255).astype(np.uint8)


def _oblique_eye(
    center: np.ndarray,
    dist: float,
    azimuth_rad: float,
    elev_rad: float,
    y_sign: float,
) -> np.ndarray:
    """Eye on a sphere around center (world y-up after flip_y when y_sign=+1)."""
    horiz = dist * math.cos(elev_rad)
    y = float(center[1]) + y_sign * dist * math.sin(elev_rad)
    x = float(center[0]) + horiz * math.cos(azimuth_rad)
    z = float(center[2]) + horiz * math.sin(azimuth_rad)
    return np.array([x, y, z], dtype=np.float32)


def make_views(bbox_min, bbox_max, res_w, res_h, view_names, world_y_up: bool = False):
    """按 bbox 大小定标准三视图相机参数。

    ``world_y_up=False``（默认）：原始 TRELLIS solo 输出，峰值朝 −y。
    ``world_y_up=True``：AnchorWorld ``flip_y`` 后的融合场景，峰值朝 +y。
    """
    center = 0.5 * (bbox_min + bbox_max)
    size = np.max(bbox_max - bbox_min)
    dist = max(size * 1.6, 0.5)  # 保证收得下
    y_sign = 1.0 if world_y_up else -1.0
    up_y = np.array([0.0, y_sign, 0.0], dtype=np.float32)

    views = {}
    if "top" in view_names:
        eye = center + np.array([0.0, y_sign * dist, 0.0], dtype=np.float32)
        up = np.array([0.0, 0.0, -y_sign], dtype=np.float32)
        views["top"] = make_camera(eye, center, up, res_w, res_h, fov_y_deg=40.0)
    if "oblique" in view_names:
        eye = _oblique_eye(center, dist, math.pi / 4.0, math.radians(35.0), y_sign)
        views["oblique"] = make_camera(eye, center, up_y, res_w, res_h, fov_y_deg=40.0)
    if "oblique2" in view_names:
        eye = _oblique_eye(center, dist, math.pi * 5.0 / 4.0, math.radians(35.0), y_sign)
        views["oblique2"] = make_camera(eye, center, up_y, res_w, res_h, fov_y_deg=40.0)
    if "low" in view_names:
        eye = _oblique_eye(center, dist, math.pi / 4.0, math.radians(18.0), y_sign)
        views["low"] = make_camera(eye, center, up_y, res_w, res_h, fov_y_deg=40.0)
    if "high" in view_names:
        eye = _oblique_eye(center, dist, math.pi / 4.0, math.radians(58.0), y_sign)
        views["high"] = make_camera(eye, center, up_y, res_w, res_h, fov_y_deg=40.0)
    if "side" in view_names:
        eye = center + np.array([dist, 0.0, 0.0], dtype=np.float32)
        views["side"] = make_camera(eye, center, up_y, res_w, res_h, fov_y_deg=40.0)
    if "side_neg" in view_names:
        eye = center + np.array([-dist, 0.0, 0.0], dtype=np.float32)
        views["side_neg"] = make_camera(eye, center, up_y, res_w, res_h, fov_y_deg=40.0)
    if "front" in view_names:
        eye = center + np.array([0.0, 0.0, dist], dtype=np.float32)
        views["front"] = make_camera(eye, center, up_y, res_w, res_h, fov_y_deg=40.0)
    if "back" in view_names:
        eye = center + np.array([0.0, 0.0, -dist], dtype=np.float32)
        views["back"] = make_camera(eye, center, up_y, res_w, res_h, fov_y_deg=40.0)
    return views


def resolve_world_y_up(ply_path: str, world_y_up: bool | None = None) -> bool:
    """决定渲染朝向约定。显式传参优先；否则读 PLY 同目录 meta 的 flip_y。

    AnchorWorld 融合场景（flip_y=true）表面朝 +y，TRELLIS solo 输出朝 −y；
    朝向选反会从世界底面看，整图偏黑（2026-10-16 教训）。查找顺序：
    ``<stem>_meta.json`` → 同目录 ``gaussians_scene_meta.json``（ringfix 等
    派生 PLY 共用主 meta）→ 都没有回退 False。
    """
    if world_y_up is not None:
        return bool(world_y_up)
    import json
    ply = Path(ply_path)
    cands = [ply.with_name(ply.stem + "_meta.json"),
             ply.with_name("gaussians_scene_meta.json")]
    for meta_path in cands:
        if not meta_path.is_file():
            continue
        try:
            flip_y = bool(json.loads(meta_path.read_text()).get("flip_y", False))
        except Exception:
            continue
        print(f"[render] world_y_up 自动 ← {meta_path.name} flip_y={flip_y}")
        return flip_y
    print("[render] world_y_up 自动 ← 无 meta，回退 False（solo 约定 −y）")
    return False


def render_ply(ply_path: str, out_dir: str, res: int = 800, views: str = DEFAULT_VIEWS,
               kernel_size: float = 0.1, world_y_up: bool | None = None) -> list[str]:
    """渲染一个 .ply 到多视图 PNG。返回 saved paths。"""
    from PIL import Image

    os.makedirs(out_dir, exist_ok=True)
    view_names = _parse_views(views)
    world_y_up = resolve_world_y_up(ply_path, world_y_up)

    gs = load_ply_gs(ply_path)
    xyz = gs["xyz"].cpu().numpy()
    bbox_min = xyz.min(0)
    bbox_max = xyz.max(0)

    cams = make_views(bbox_min, bbox_max, res, res, view_names, world_y_up=world_y_up)
    stem = Path(ply_path).stem

    saved = []
    for name, cam in cams.items():
        img = render_gs(gs, cam, kernel_size=kernel_size)
        p = os.path.join(out_dir, f"{stem}_{name}.png")
        Image.fromarray(img).save(p)
        saved.append(p)
        print(f"[render] {name} → {p}  ({img.shape[1]}×{img.shape[0]})")
    return saved


def render_tiles_dir(run_dir: str, out_dir: str, grid_w: int, grid_h: int,
                     res: int = 400, views: str = "top") -> list[str]:
    """对 outputs/<run>/<x>,<y>/*.ply 批量出小图（默认只 top view，方便 3×3 拼贴）。"""
    from PIL import Image

    os.makedirs(out_dir, exist_ok=True)
    view_names = _parse_views(views)
    if len(view_names) != 1:
        raise ValueError("tiles-dir mode 只支持单视图")
    view = view_names[0]

    saved = []
    tile_imgs: dict[tuple[int, int], np.ndarray] = {}
    for y in range(grid_h):
        for x in range(grid_w):
            tile_dir = Path(run_dir) / f"{x},{y}"
            # 优先找 gaussians.ply / rescaled.ply / mesh.ply
            cands = [tile_dir / "gaussians_rescaled.ply", tile_dir / "gaussians.ply",
                     tile_dir / "mesh.ply"]
            ply = next((c for c in cands if c.exists()), None)
            if ply is None:
                print(f"[render] tile ({x},{y}) 无 ply，跳过")
                continue
            gs = load_ply_gs(str(ply))
            xyz = gs["xyz"].cpu().numpy()
            cams = make_views(xyz.min(0), xyz.max(0), res, res, view_names)
            img = render_gs(gs, cams[view])
            p = os.path.join(out_dir, f"tile_{x}_{y}_{view}.png")
            Image.fromarray(img).save(p)
            saved.append(p)
            tile_imgs[(x, y)] = img
            print(f"[render] tile ({x},{y}) → {p}")
            del gs
            torch.cuda.empty_cache()

    # 拼一张 grid overview
    if tile_imgs:
        H = W = res
        canvas = np.full((H * grid_h, W * grid_w, 3), 255, dtype=np.uint8)
        for (x, y), img in tile_imgs.items():
            canvas[y * H:(y + 1) * H, x * W:(x + 1) * W] = img
        overview = os.path.join(out_dir, f"grid_{grid_w}x{grid_h}_{view}.png")
        Image.fromarray(canvas).save(overview)
        saved.append(overview)
        print(f"[render] overview → {overview}")
    return saved


def main(ply: str | None = None,
         out: str = "previews",
         res: int = 800,
         views: str = DEFAULT_VIEWS,
         kernel_size: float = 0.1,
         world_y_up: bool | None = None,
         tiles_dir: str | None = None,
         grid: tuple[int, int] | None = None) -> None:
    """CLI entry."""
    if tiles_dir:
        if grid is None:
            raise ValueError("--tiles-dir 需要同时 --grid W H")
        render_tiles_dir(tiles_dir, out, grid[0], grid[1], res=res, views=views)
    elif ply:
        render_ply(ply, out, res=res, views=views, kernel_size=kernel_size, world_y_up=world_y_up)
    else:
        raise ValueError("提供 --ply 或 (--tiles-dir + --grid)")


if __name__ == "__main__":
    import fire
    fire.Fire(main)
