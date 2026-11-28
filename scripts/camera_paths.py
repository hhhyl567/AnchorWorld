"""camera_paths.py — 逐帧相机轨迹发生器。

Build12 从 render_orbit_video 里抽出来，独立成模块以便：
- 单元测试几何正确性（不依赖 CUDA / DGR）
- 多个视频脚本（orbit / gallery / debug 视图）共用
- 未来加 spline / dolly-zoom / 分段慢动作时只改一个文件

每个 path 生成器都是：
    frames(center: (3,) np.float32, size: float, N: int, **kw) -> list[Frame]

其中 `Frame = {"eye", "target", "up"}`，都是 np.float32 shape (3,)。
`size` 是场景 bbox 的 max axis（用来自适应 radius / distance）。

坐标约定沿用 render_tile_previews：TRELLIS y-up，OpenCV 相机（+z forward）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np


@dataclass
class Frame:
    """单帧相机 pose；渲染器只需要这三个向量。"""

    eye: np.ndarray       # (3,) float32
    target: np.ndarray    # (3,) float32
    up: np.ndarray        # (3,) float32


def _y_up(world_y_up: bool = False) -> np.ndarray:
    # Build16.1 默认：未翻 y 的 TRELLIS 场景峰值朝 −y，相机 up 也用 −y。
    # AnchorWorld ``flip_y=True`` 后峰值朝 +y（与 render_tile_previews 一致），
    # 此时传 ``world_y_up=True``。
    s = 1.0 if world_y_up else -1.0
    return np.array([0.0, s, 0.0], dtype=np.float32)


def _eye_y(center_y: float, radius: float, elev_rad: float, world_y_up: bool = False) -> float:
    """Elevation offset along world vertical; + toward ``up``."""
    sign = 1.0 if world_y_up else -1.0
    return float(center_y + sign * radius * math.sin(elev_rad))


# ---------------------------------------------------------------------------
# path generators
# ---------------------------------------------------------------------------


def orbit(center: np.ndarray, size: float, frames: int,
          radius_scale: float = 1.8,
          elevation_deg: float = 45.0,
          direction: str = "cw",
          start_deg: float = 0.0,
          world_y_up: bool = False) -> List[Frame]:
    """经典圆环 orbit：固定 elevation，绕 y 轴一圈。

    Build15 起 elevation 默认从 20° 抬到 45° —— 场景是 x-z 平面上的
    tile grid，y 范围通常只有 [-0.5, 0.5]（bbox_size ≈ 3 的 5x5 场景更甚），
    elevation<30° 时 eye 几乎和场景等高，画面上看是仰角"从下往上"看。
    45° 是俯视/水平的折衷，`top_down` 提供更极端的俯视。

    ``world_y_up``：AnchorWorld ``flip_y`` 场景用 True（与静帧 preview 一致）。
    """
    radius = max(size * radius_scale, 0.5)
    elev = math.radians(elevation_deg)
    sign = -1.0 if direction.lower() == "ccw" else 1.0
    up = _y_up(world_y_up)
    out: List[Frame] = []
    for i in range(frames):
        az = math.radians(start_deg) + sign * (2.0 * math.pi) * (i / frames)
        y = _eye_y(center[1], radius, elev, world_y_up)
        r_xz = radius * math.cos(elev)
        eye = np.array([
            center[0] + r_xz * math.cos(az),
            y,
            center[2] + r_xz * math.sin(az),
        ], dtype=np.float32)
        out.append(Frame(eye=eye, target=center.astype(np.float32), up=up))
    return out


def dolly_in(center: np.ndarray, size: float, frames: int,
             start_scale: float = 3.0,
             end_scale: float = 1.1,
             elevation_deg: float = 40.0,
             azimuth_deg: float = 30.0,
             swing_deg: float = 20.0,
             world_y_up: bool = False) -> List[Frame]:
    """镜头从远处推近，同时轻微左右摆（swing）打破呆板直线。

    - 距离从 start_scale*size 平滑（余弦缓入缓出）到 end_scale*size
    - azimuth 在中心 azimuth_deg ± swing_deg 内摆动一次
    """
    elev = math.radians(elevation_deg)
    az_center = math.radians(azimuth_deg)
    swing = math.radians(swing_deg)
    up = _y_up(world_y_up)
    out: List[Frame] = []
    if frames <= 0:
        return out
    for i in range(frames):
        t = i / max(1, frames - 1)                   # 0..1
        ease = 0.5 - 0.5 * math.cos(t * math.pi)     # smoothstep-ish
        radius = max((start_scale + (end_scale - start_scale) * ease) * size, 0.3)
        az = az_center + swing * math.sin(2.0 * math.pi * t)
        y = _eye_y(center[1], radius, elev, world_y_up)
        r_xz = radius * math.cos(elev)
        eye = np.array([
            center[0] + r_xz * math.cos(az),
            y,
            center[2] + r_xz * math.sin(az),
        ], dtype=np.float32)
        out.append(Frame(eye=eye, target=center.astype(np.float32), up=up))
    return out


def dual_ring(center: np.ndarray, size: float, frames: int,
              radius_scale: float = 1.8,
              elev_low_deg: float = 25.0,
              elev_high_deg: float = 65.0,
              revolutions: float = 1.0,
              direction: str = "cw",
              world_y_up: bool = False) -> List[Frame]:
    """两条 elevation 之间的螺旋轨道：先低圈后高圈,交叉时平滑过渡。"""
    radius = max(size * radius_scale, 0.5)
    sign = -1.0 if direction.lower() == "ccw" else 1.0
    up = _y_up(world_y_up)
    out: List[Frame] = []
    for i in range(frames):
        t = i / max(1, frames - 1)
        # elevation 用余弦从低到高再回：三段更有节奏
        elev_deg = elev_low_deg + (elev_high_deg - elev_low_deg) * (
            0.5 - 0.5 * math.cos(2.0 * math.pi * t)
        )
        elev = math.radians(elev_deg)
        az = sign * (2.0 * math.pi * revolutions) * t
        y = _eye_y(center[1], radius, elev, world_y_up)
        r_xz = radius * math.cos(elev)
        eye = np.array([
            center[0] + r_xz * math.cos(az),
            y,
            center[2] + r_xz * math.sin(az),
        ], dtype=np.float32)
        out.append(Frame(eye=eye, target=center.astype(np.float32), up=up))
    return out


def arc(center: np.ndarray, size: float, frames: int,
        radius_scale: float = 1.8,
        start_az_deg: float = -60.0,
        end_az_deg: float = 60.0,
        elevation_deg: float = 45.0,
        target_drift: float = 0.0,
        world_y_up: bool = False) -> List[Frame]:
    """半月形弧线：azimuth 从 start 缓入缓出到 end，不闭环。

    target_drift ∈ [0,1]：终点 target 沿 world-up 抬升 drift * size。
    """
    elev = math.radians(elevation_deg)
    a0 = math.radians(start_az_deg)
    a1 = math.radians(end_az_deg)
    radius = max(size * radius_scale, 0.5)
    up = _y_up(world_y_up)
    out: List[Frame] = []
    drift_sign = 1.0 if world_y_up else -1.0
    for i in range(frames):
        t = i / max(1, frames - 1)
        ease = 0.5 - 0.5 * math.cos(t * math.pi)
        az = a0 + (a1 - a0) * ease
        y = _eye_y(center[1], radius, elev, world_y_up)
        r_xz = radius * math.cos(elev)
        eye = np.array([
            center[0] + r_xz * math.cos(az),
            y,
            center[2] + r_xz * math.sin(az),
        ], dtype=np.float32)
        tgt = center.astype(np.float32).copy()
        tgt[1] += drift_sign * target_drift * size * ease
        out.append(Frame(eye=eye, target=tgt, up=up))
    return out


def spline(center: np.ndarray, size: float, frames: int,
           control_points: List[tuple] | None = None,
           closed: bool = True,
           world_y_up: bool = False) -> List[Frame]:
    """Catmull-Rom 样条通过一组 (az_deg, elev_deg, radius_scale) 控制点。

    control_points 默认走一条 "低远 → 高近 → 侧面平飞" 的三段曲线；
    closed=True 时首尾接回，视频循环无缝。
    """
    if control_points is None:
        # 默认镜头语言：low-wide 远景 → 顶视俯瞰 → 侧面平飞 → 反侧 → 回原点
        control_points = [
            (0.0,    5.0,  2.8),
            (90.0,   45.0, 1.6),
            (180.0,  15.0, 2.0),
            (270.0,  35.0, 1.6),
        ]
    cps = [(math.radians(a), math.radians(e), r) for (a, e, r) in control_points]
    n = len(cps)
    if n < 2:
        raise ValueError("spline 至少需要 2 个控制点")
    up = _y_up(world_y_up)
    out: List[Frame] = []

    def sample(seg_t: float, p0, p1, p2, p3):
        # Catmull-Rom (tension 0.5)
        t = seg_t
        t2 = t * t
        t3 = t2 * t
        vals = []
        for k in range(3):  # 对 az / elev / radius 分别插
            a, b, c, d = p0[k], p1[k], p2[k], p3[k]
            v = 0.5 * ((2 * b) + (-a + c) * t
                      + (2 * a - 5 * b + 4 * c - d) * t2
                      + (-a + 3 * b - 3 * c + d) * t3)
            vals.append(v)
        return vals

    total_segs = n if closed else (n - 1)
    for i in range(frames):
        u = (i / frames) * total_segs if closed else (i / max(1, frames - 1)) * total_segs
        seg = int(math.floor(u)) % total_segs
        seg_t = u - math.floor(u)
        if closed:
            p0 = cps[(seg - 1) % n]
            p1 = cps[seg % n]
            p2 = cps[(seg + 1) % n]
            p3 = cps[(seg + 2) % n]
        else:
            p0 = cps[max(0, seg - 1)]
            p1 = cps[seg]
            p2 = cps[min(n - 1, seg + 1)]
            p3 = cps[min(n - 1, seg + 2)]
        az, elev, rscale = sample(seg_t, p0, p1, p2, p3)
        radius = max(rscale * size, 0.3)
        y = _eye_y(center[1], radius, elev, world_y_up)
        r_xz = radius * math.cos(elev)
        eye = np.array([
            center[0] + r_xz * math.cos(az),
            y,
            center[2] + r_xz * math.sin(az),
        ], dtype=np.float32)
        out.append(Frame(eye=eye, target=center.astype(np.float32), up=up))
    return out


def top_down(center: np.ndarray, size: float, frames: int,
             radius_scale: float = 1.4,
             elevation_deg: float = 70.0,
             direction: str = "cw",
             start_deg: float = 0.0,
             world_y_up: bool = False) -> List[Frame]:
    """俯视圆环：`orbit` 的高 elevation 特化预设。

    默认 70° 让画面几乎是"从上往下"看，同时保留一定倾斜以保持 3D 立体
    感（纯 90° top-down 会退化到 2D 平面图）。半径也拉近到 1.4×，因为
    俯视时视角远远收得下更宽的场景。
    """
    return orbit(center, size, frames,
                 radius_scale=radius_scale,
                 elevation_deg=elevation_deg,
                 direction=direction,
                 start_deg=start_deg,
                 world_y_up=world_y_up)


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------


PathFn = Callable[..., List[Frame]]

PATHS: Dict[str, PathFn] = {
    "orbit": orbit,
    "dolly_in": dolly_in,
    "dual_ring": dual_ring,
    "arc": arc,
    "spline": spline,
    "top_down": top_down,
}


def make_path(name: str, center: np.ndarray, size: float, frames: int, **kw) -> List[Frame]:
    """按名字派发到具体 path 生成器。未知 name 抛 ValueError。"""
    if name not in PATHS:
        raise ValueError(f"unknown camera path: {name!r}. available: {list(PATHS)}")
    fn = PATHS[name]
    # 只把 fn 认识的 kwarg 传下去，其它忽略，避免上层 CLI 一堆 None 撞进去
    import inspect
    sig = inspect.signature(fn)
    accepted = {k: v for k, v in kw.items()
                if k in sig.parameters and v is not None}
    return fn(center, size, frames, **accepted)
