"""width_from_ink：墨迹宽度直接驱动 3D 带宽（core/topo_field.py）。"""
from __future__ import annotations

import numpy as np
from PIL import Image

from core.topo_field import skeleton_distance_weights


def _make_map(tmp_path, widths):
    """横向三条水平带，y 居中三段，宽度（像素）分别为 widths。"""
    S = 256
    img = np.full((S, S, 3), 255, dtype=np.uint8)
    xs = np.array_split(np.arange(S), len(widths))
    for wdt, xseg in zip(widths, xs):
        y0, y1 = S // 2 - wdt // 2, S // 2 + wdt // 2
        img[y0:y1, xseg[0]: xseg[-1] + 1] = 0
    p = tmp_path / "m.png"
    Image.fromarray(img).save(p)
    return str(p)


def _w_at(path, y_frac, x_frac, **kw):
    planar = np.array([[x_frac * 3.0, y_frac * 3.0]])  # extent=3
    return float(skeleton_distance_weights(path, "black", planar, extent=3.0, **kw)[0])


def test_ink_width_controls_band(tmp_path):
    """细线段带宽 < 粗线段带宽；全局 half_width 模式不受影响。"""
    path = _make_map(tmp_path, [6, 48])
    # extent=3, 256px → px_per_wvox = 256/3/64 ≈ 1.333；6px 半宽≈2.25 体素
    # 在离线 4 体素（≈5.3px）处：细段应 w=0，粗段应 w=1
    kw = dict(flip_y=False, half_width=3.5, shoulder=1.0)
    off = 5.3 / 256  # 5.3px 换成图比例（planar y 方向）
    w_thin = _w_at(path, 0.5 + off, 0.15, width_from_ink=True, width_scale=1.0, **kw)
    w_thick = _w_at(path, 0.5 + off, 0.85, width_from_ink=True, width_scale=1.0, **kw)
    assert w_thin == 0.0
    assert w_thick == 1.0
    # 关闭 width_from_ink：两段行为一致（都由 half_width 决定）
    w1 = _w_at(path, 0.5 + off, 0.15, **kw)
    w2 = _w_at(path, 0.5 + off, 0.85, **kw)
    assert abs(w1 - w2) < 1e-6


def test_width_scale_shrinks(tmp_path):
    """width_scale=0.5 时粗段有效半宽减半。"""
    path = _make_map(tmp_path, [48])
    kw = dict(flip_y=False, half_width=3.5, shoulder=1.0)
    # 48px 带 → 半宽 24px ≈ 18 体素；scale 0.5 → 9 体素。
    # 离骨架 12 体素（≈16px）处：scale=1 时 w=1，scale=0.5 时 w=0
    off = 16.0 / 256
    w_full = _w_at(path, 0.5 + off, 0.5, width_from_ink=True, width_scale=1.0, **kw)
    w_half = _w_at(path, 0.5 + off, 0.5, width_from_ink=True, width_scale=0.5, **kw)
    assert w_full == 1.0
    assert w_half == 0.0


def test_min_half_width_floor(tmp_path):
    """亚体素细线被 min_half_width 抬到下限；粗段不受影响。"""
    path = _make_map(tmp_path, [4, 48])   # 4px → 半宽 2px ≈ 1.5 体素（亚分辨率）
    kw = dict(flip_y=False, half_width=3.5, shoulder=1.0)
    # 细段：无下限时 4px 外 w=0（带芯亚体素）；floor=2.5 后抬升
    offs = [2.0, 3.0, 4.0]
    for offpx in offs:
        off = offpx / 256
        a = _w_at(path, 0.5 + off, 0.15, width_from_ink=True, **kw)
        b = _w_at(path, 0.5 + off, 0.15, width_from_ink=True,
                  min_half_width=2.5, **kw)
        assert b > a
    assert _w_at(path, 0.5 + 2.0/256, 0.15, width_from_ink=True,
                 min_half_width=2.5, **kw) == 1.0
    # 远处（5px，超出 floor+shoulder）仍都为 0：floor 不产生无限带
    assert _w_at(path, 0.5 + 5.0/256, 0.15, width_from_ink=True,
                 min_half_width=2.5, **kw) == 0.0
    # 粗段：floor 不改变粗段（48px 半宽 24px ≈ 18 体素 > 2.5）
    off_far = 16.0 / 256
    w_a = _w_at(path, 0.5 + off_far, 0.85, width_from_ink=True, **kw)
    w_b = _w_at(path, 0.5 + off_far, 0.85, width_from_ink=True,
                min_half_width=2.5, **kw)
    assert abs(w_a - w_b) < 1e-6
