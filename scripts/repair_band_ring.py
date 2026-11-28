#!/usr/bin/env python3
"""带邻白环修复（输出后处理，高斯级 inpainting，只作用于带邻环）。

机理（2026-10-10 诊断）：连续物体（河）周围 d≤ring 环内的白色像素 ~100% 是
**顶视覆盖率≈0** 的弱发射柱（带外 env 弱发射柱为主 + 少量水缘 lip）——背景透出，
非白色涂装。cond 重染/几何切割两线均已证伪（弱发射是解码器对"非自然表面"的
固有行为）。2026-10-14 进一步诊断：空洞柱的内容多为**竖直细高斯**（针/片），
顶视脚印亚像素，克隆/放大 scale 均无效；且 cache/world_coords.pt 的高度坐标系
与输出 PLY 不一致（偏差 ~15 体素），不能用于投影定位。

本脚本在**输出 PLY 层面**做定向修复：
  修复范围 = 渲染带（topo 邻域 d_core≤vicin 内覆盖率 ≥0.5 的柱）向外扩 ring
  体素，整体限制在 vicin 内——渲染物体常比 topo 骨架带宽，仅按 d_core≤ring
  会漏掉渲染体边缘的岸/唇空洞。
  目标柱 = 修复范围内顶视覆盖率 < cov_thresh 的柱 ∪ 环内近白柱（有覆盖但渲染
  近白的异常表面），再 dilate 1 体素吃掉水缘亚像素白缝。
  另加褪色接缝重染：环内有覆盖柱中，渲染色相对同域（带内/带外）邻域中位色
  「显著更亮且显著更灰」（min 通道高出 >0.12 且饱和度 < 邻域 0.7 倍）的柱，
  是切割截面被重染后褪色的接缝（解码器对非自然截面的固有弱外观，demo10
  实测汇口岸沿浅灰绿条带，env 壳层体素）。这类柱不补几何，直接把该柱近表面
  高斯的 f_dc 向邻域中位色拉 0.8——判据全部相对邻域，无类别/绝对色特化。
  （柱心按柱表面高度投影——表面高度图 S 从 PLY 每柱 z 的 p15 统计，空柱用
  同域最近邻填补；带内/带外分开填，水面/地面高度互不污染）。
  修复单元 = 水平盖片：σ_xy=0.45 体素、σ_y=0.12 体素的扁圆高斯，identity
  旋转，opacity 0.85，颜色取目标柱邻域（10 体素）同域有覆盖柱的中位色 +
  小噪声，每柱 24 片抖动铺满柱截面。全部操作与物体类别无关。

**普适性**：世界几何（网格分辨率 W×H×Hz、体素/单位 vpu、世界原点、z 翻转）
全部从 run 自身推导——`gaussians_scene_meta.json` 的 world_voxel + config 的
window_size/tile_span + PLY 边界吸附体素网格 + config 的 flip_y，不写死任何
demo 常数。坐标约定（2026-10-14 实测标定）：柱 (gx,gy) ↔ 世界
``x = gx/vpu + x0, z = z1 − gy/vpu``（flip_y=True 时 z 是镜像的！）；渲染器
v 轴为 ``v = (0.5 + ndc_y/2)·res``（与直觉符号相反）。镜像与翻转单独错一个会
恰好抵消，务必同时保持正确。

用法：
    python scripts/repair_band_ring.py outputs/<run> [--ring 4] [--vicin 12]

不改原 PLY：写 <run>/gaussians_scene_ringfix.ply 与 _ringfix previews。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

import render_tile_previews as rtp  # noqa: E402
from core.topo_field import skeleton_distance_weights  # noqa: E402
from diff_gaussian_rasterization import (  # noqa: E402
    GaussianRasterizationSettings,
    GaussianRasterizer,
)
from scipy.ndimage import (  # noqa: E402
    binary_dilation,
    distance_transform_edt,
    uniform_filter,
)
from scipy.spatial import cKDTree  # noqa: E402


def render_coverage(gs, cam, res):
    device = gs["xyz"].device
    H = W = res
    settings = GaussianRasterizationSettings(
        image_height=H, image_width=W,
        tanfovx=math.tan(cam["fov_x_rad"] * 0.5),
        tanfovy=math.tan(cam["fov_y_rad"] * 0.5),
        kernel_size=0.1,
        subpixel_offset=torch.zeros((H, W, 2), device=device),
        bg=torch.zeros(3, device=device), scale_modifier=1.0,
        viewmatrix=cam["world_view_transform"].to(device),
        projmatrix=cam["full_proj_transform"].to(device),
        sh_degree=0, campos=cam["camera_center"].to(device),
        prefiltered=False, debug=False)
    r = GaussianRasterizer(raster_settings=settings)
    n = gs["xyz"].shape[0]
    with torch.no_grad():
        img, _ = r(means3D=gs["xyz"], means2D=torch.zeros_like(gs["xyz"]),
                   shs=None, colors_precomp=torch.ones((n, 3), device=device),
                   opacities=torch.sigmoid(gs["opacity_logit"]).unsqueeze(-1),
                   scales=torch.exp(gs["scales"]),
                   rotations=torch.nn.functional.normalize(gs["rotations"], dim=-1),
                   cov3D_precomp=None)
    return img.clamp(0, 1).mean(0).cpu().numpy()


def derive_grid(run, cfg, xyz):
    """从 run 自身推导体素柱网格 ↔ 世界坐标的仿射映射。

    返回 dict：
      W,H      柱网格分辨率（meta.world_voxel 的前两维）
      vpu      体素/世界单位（window_size / tile_span）
      x0       世界 x 原点（PLY 边界吸附体素网格）
      flip     z 轴是否镜像（config filaments.flip_y）
      z1/z0    世界 z 边界（flip 时 z1=z_max，否则 z0=z_min）
      y_hi     高度网格顶（Hz/(2·vpu)，高度网格以 0 为中心）
    """
    meta_p = run / "gaussians_scene_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    W, H, Hz = (meta.get("world_voxel") or [192, 192, 64])[:3]
    aw = cfg.get("anchorworld", {})
    vpu = float(aw.get("window_size", 64)) / float(aw.get("tile_span", 1.0))
    flip = bool(cfg["filaments"].get("flip_y", True))
    x0 = float(np.round(xyz[:, 0].min() * vpu) / vpu)
    z1 = float(np.round(xyz[:, 2].max() * vpu) / vpu)
    z0 = float(np.round(xyz[:, 2].min() * vpu) / vpu)
    return dict(W=int(W), H=int(H), Hz=int(Hz), vpu=vpu, flip=flip,
                x0=x0, z1=z1, z0=z0, y_hi=Hz / (2.0 * vpu))


def column_pixels(cam, res, y_world, gm):
    """体素柱中心 → 顶视图像素坐标。

    ``y_world``: ``[W,H]`` 每柱世界高度图。透视顶视下柱的像素位置随高度
    移动——边缘柱用固定高度投影会错位数像素，应传柱的真实表面高度。
    """
    gx, gy = np.meshgrid(np.arange(gm["W"]), np.arange(gm["H"]), indexing="ij")
    proj = cam["full_proj_transform"].numpy().T
    z = gm["z1"] - gy / gm["vpu"] if gm["flip"] else gm["z0"] + gy / gm["vpu"]
    w = np.stack([gx / gm["vpu"] + gm["x0"], np.asarray(y_world, dtype=np.float64),
                  z, np.ones_like(gx)], -1).reshape(-1, 4)
    clip = w @ proj.T
    u = (clip[:, 0] / clip[:, 3] * 0.5 + 0.5) * res
    v = (0.5 + clip[:, 1] / clip[:, 3] * 0.5) * res
    return np.stack([u, v], 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ring", type=float, default=4.0, help="自渲染带外扩的环宽（体素）")
    ap.add_argument("--vicin", type=float, default=12.0,
                    help="topo 带邻域上限（体素，d_core≤vicin），防止修补远离带的环境洞")
    ap.add_argument("--cov", type=float, default=0.15, help="目标柱覆盖阈值")
    ap.add_argument("--res", type=int, default=2048)
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    fil = cfg["filaments"]

    ply_path = run / "gaussians_scene.ply"
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"].data
    gs = rtp.load_ply_gs(str(ply_path))
    xyz = gs["xyz"].cpu().numpy()
    gm = derive_grid(run, cfg, xyz)
    W, H, vpu = gm["W"], gm["H"], gm["vpu"]
    print(f"网格 {W}×{H}，vpu={vpu:.0f}，x0={gm['x0']:.3f}，"
          f"z{'1' if gm['flip'] else '0'}={gm['z1' if gm['flip'] else 'z0']:.3f}（flip={gm['flip']}）")

    gx, gy = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
    planar = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=1).astype(np.float64) / vpu
    wmap = skeleton_distance_weights(
        fil["image"], fil["classes"][0].get("color", "black"), planar,
        extent=W / vpu,
        flip_y=gm["flip"], half_width=float(fil["half_width"]),
        shoulder=float(fil.get("shoulder", 2.0)),
        color_tol=float(fil.get("color_tol", 0.25)),
        width_from_ink=bool(fil.get("width_from_ink", False)),
        width_scale=float(fil.get("width_scale", 1.0)),
        min_half_width=float(fil.get("min_half_width", 0.0)),
    ).reshape(W, H) ** float(fil.get("w_power", 1.0))
    d_core = distance_transform_edt(~(wmap > 0.5))

    cam = rtp.make_views(xyz.min(0), xyz.max(0), args.res, args.res, ["top"],
                         world_y_up=True)["top"]
    covg = render_coverage(gs, cam, args.res)

    # 每柱高斯索引 + 柱自身高斯 z 统计（柱必须有"自己的"表面层高斯——
    # 像素被邻近柱覆盖不代表本柱有可用材料）
    vx = np.clip(np.rint((xyz[:, 0] - gm["x0"]) * vpu).astype(int), 0, W - 1)
    if gm["flip"]:
        vy = np.clip(np.rint((gm["z1"] - xyz[:, 2]) * vpu).astype(int), 0, H - 1)
    else:
        vy = np.clip(np.rint((xyz[:, 2] - gm["z0"]) * vpu).astype(int), 0, H - 1)
    cols_of = {}
    for gi, (cx, cy) in enumerate(zip(vx, vy)):
        cols_of.setdefault((int(cx), int(cy)), []).append(gi)
    own_n = np.zeros((W, H), dtype=np.int32)
    own_ztop = np.full((W, H), np.nan)   # 体素 z 的 p15 ≈ 柱可见表面
    for (cx, cy), idxs in cols_of.items():
        own_n[cx, cy] = len(idxs)
        zw = xyz[idxs, 1]                    # 世界高度 → 体素 z（向下增大）
        zv = (gm["y_hi"] - zw) * vpu
        own_ztop[cx, cy] = float(np.percentile(zv, 15))
    has_own = own_n >= 5

    # 柱表面高度图 S（体素 z）：全部从 PLY 自身统计。注意不要用
    # cache/world_coords.pt 的 estimate_ground_map——它的高度坐标系与输出
    # PLY 不一致（实测偏差 ~15 体素），透视顶视下会造成 ~45px 投影错位，
    # 目标定位与验证会全部失准（2026-10-14 诊断）。
    # 带内/带外分别用同域最近邻填补空柱，水面/地面高度互不污染。
    inband_map = wmap > 0.3

    def _fill(mask):
        valid = mask & has_own
        if not valid.any():
            fb = own_ztop[has_own]
            return np.full((W, H), float(np.nanmedian(fb)) if len(fb) else 32.0)
        inds = distance_transform_edt(~valid, return_indices=True,
                                      return_distances=False)
        return own_ztop[tuple(inds)]

    g = np.where(inband_map, _fill(inband_map), _fill(~inband_map))

    # 放置高度：地形是低频信号，树/建筑内容顶是高频——用 9×9 均值把
    # 稀疏高物的 p15 拉回局部地表，否则盖片会悬浮在树冠高度（顶视下
    # 因透视放大成散落色斑，2026-10-14 诊断）。目标定位仍用未平滑的 g。
    g_place = uniform_filter(g, size=9)

    # 柱心投影用柱的真实表面高度——透视顶视下柱的像素位置随高度移动
    px = column_pixels(cam, args.res, gm["y_hi"] - g / vpu, gm)
    px_i = np.clip(np.rint(px).astype(int), 0, args.res - 1)
    col_cov = covg[px_i[:, 1].reshape(W, H), px_i[:, 0].reshape(W, H)]

    color = np.asarray(
        Image.open(run / "previews_hi" / "gaussians_scene_top.png").convert("RGB"),
        dtype=np.float32) / 255.0 if (run / "previews_hi").is_dir() else None
    if color is None:
        rtp.render_ply(str(ply_path), str(run / "previews_hi"), res=args.res,
                       views="top", world_y_up=True)
        color = np.asarray(Image.open(run / "previews_hi" / "gaussians_scene_top.png").convert("RGB"), dtype=np.float32) / 255.0
    col_rgb = color[px_i[:, 1].reshape(W, H), px_i[:, 0].reshape(W, H)]

    # 修复范围：渲染带（topo 邻域内实际被覆盖的柱）向外扩 ring 体素，整体限制在
    # topo 带 vicin 体素邻域内——渲染出的物体常比 topo 骨架带更宽/有偏移（生成不
    # 精确跟随带），仅按 d_core≤ring 会漏掉渲染体自身边缘的岸/唇空洞
    # （2026-10-14 用户框选的残余白斑即此情形）。
    vicin = d_core <= args.vicin
    band_cols = vicin & (col_cov >= 0.5)
    ring = (distance_transform_edt(~band_cols) <= args.ring) & vicin
    # 目标 = 环内覆盖空洞柱 ∪ 环内近白柱（有覆盖但渲染近白的异常表面——
    # 修补色取邻域非白/非蓝中位，正常白色物体不在环内故不受影响）
    # 再向外 dilate 1 体素：盖片略微压过水缘/岸缘，吃掉交界处的亚像素白缝。
    near_white = ring & (col_rgb.min(2) > 0.85)
    targets = ring & (col_cov < args.cov) | near_white
    targets = binary_dilation(targets, structure=np.ones((3, 3))) & ring
    targets = np.argwhere(targets)

    # 局部中位色：每个目标用其邻域（半径 local_r 体素）内同域（带内/带外）
    # 有覆盖柱的中位色——水缘补水色、公园地补浅绿、城市段补灰，避免串色。
    good = ring & (col_cov >= 0.8) & has_own
    local_r = 10.0

    def _domain_tree(mask):
        cc = np.argwhere(mask)
        if not len(cc):
            return None, None
        return cKDTree(cc.astype(float)), col_rgb[cc[:, 0], cc[:, 1]]

    tree_in, rgb_in = _domain_tree(good & inband_map)
    tree_out, rgb_out = _domain_tree(good & ~inband_map)

    def local_median_color(x, y, inb):
        lt, lc = (tree_in, rgb_in) if inb else (tree_out, rgb_out)
        if lt is None:
            return np.array([0.3, 0.5, 0.25])
        idxs = lt.query_ball_point([x, y], local_r)
        if not idxs:
            _, jj = lt.query([x, y])
            idxs = [int(jj)]
        cols = lc[idxs]
        if not inb:
            # 带外排除白/蓝（水面反光的蓝不算地表材料）
            iw = cols.min(1) > 0.85
            ib = (cols[:, 2] > cols[:, 1]) & (cols[:, 2] > cols[:, 0] * 1.1) & (cols[:, 2] > 0.35)
            keep = cols[~(iw | ib)]
            if len(keep) >= 3:
                cols = keep
        return np.median(cols, axis=0)

    # ── 褪色接缝重染（不补几何，只拉色）────────────────────────────────
    # 环内有覆盖柱中「显著更亮且更灰于同域邻域」的柱 = 切割截面褪色接缝。
    # 判据相对邻域中位色：min 通道高 >0.12 且饱和度 < 邻域 0.7 倍。
    covered = ring & (col_cov >= 0.5) & has_own
    sat = col_rgb.max(2) - col_rgb.min(2)
    faded_cols = []
    for x, y in np.argwhere(covered):
        med = local_median_color(x, y, bool(inband_map[x, y]))
        if (col_rgb[x, y].min() - med.min() > 0.12) and (
                sat[x, y] < max((med.max() - med.min()) * 0.7, 0.05)):
            faded_cols.append((int(x), int(y), med))
    n_recolor = 0
    SH = rtp.SH_C0
    for x, y, med in faded_cols:
        idxs = cols_of.get((x, y))
        if not idxs:
            continue
        idxs = np.asarray(idxs)
        zw = (gm["y_hi"] - xyz[idxs, 1]) * vpu       # 体素 z（向下增大）
        gate = (zw >= own_ztop[x, y] - 0.5) & (zw <= own_ztop[x, y] + 2.0)
        gi = idxs[gate]
        if not len(gi):
            continue
        oplog = gs["opacity_logit"].cpu().numpy()[gi]
        gi = gi[oplog > math.log(0.3 / 0.7)]
        if not len(gi):
            continue
        cur = 0.5 + SH * gs["f_dc"].cpu().numpy()[gi]
        new = np.clip(0.2 * cur + 0.8 * med[None, :], 0.0, 1.0)
        for ci in range(3):
            v[f"f_dc_{ci}"][gi] = ((new[:, ci] - 0.5) / SH).astype(v["f_dc_0"].dtype)
        n_recolor += len(gi)
    print(f"褪色接缝柱 {len(faded_cols)}，重染高斯 {n_recolor:,}")
    # 重染后刷新内存态（后续渲染用）
    if n_recolor:
        fdc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1)
        gs["f_dc"] = torch.as_tensor(fdc, dtype=gs["f_dc"].dtype,
                                     device=gs["f_dc"].device)

    # 修复单元 = 水平盖片（disk）：目标柱内容多为竖直细高斯（针/片），
    # 顶视脚印亚像素，放大 scale 无效（2026-10-14 诊断：克隆落点正确但
    # cov 仍 ≈0，scale_max≈0.005–0.016 世界单位的三轴里水平轴极小）。
    # 直接生成扁圆片：水平 σ=0.45 体素、竖直 σ=0.12 体素、identity 旋转
    # （world y 为竖直轴），颜色取邻域中位 + 小噪声，每柱 K 片抖动铺满柱截面。
    K_DISK = 24
    S_XY = math.log(0.45 / vpu)
    S_Y = math.log(0.12 / vpu)
    ALPHA85 = math.log(0.85 / 0.15)
    new_rows = {k: [] for k in v.dtype.names}
    n_fix = {"in": 0, "out": 0}
    rng = np.random.default_rng(7)
    for x, y in targets:
        x, y = int(x), int(y)
        inb = bool(inband_map[x, y])
        base = local_median_color(x, y, inb)
        yw = gm["y_hi"] - (float(g_place[x, y]) - 0.3) / vpu  # 略高于地表，避免 z-fighting
        tx = (x + 0.5) / vpu + gm["x0"]
        ty = (gm["z1"] - (y + 0.5) / vpu) if gm["flip"] else (gm["z0"] + (y + 0.5) / vpu)
        for _ in range(K_DISK):
            row = {k: 0.0 for k in v.dtype.names}
            row["x"] = tx + rng.uniform(-0.4, 0.4) / vpu
            row["z"] = ty + rng.uniform(-0.4, 0.4) / vpu
            row["y"] = yw + rng.uniform(-0.06, 0.06) / vpu
            for ci, kk in enumerate(("f_dc_0", "f_dc_1", "f_dc_2")):
                c = float(np.clip(base[ci] + rng.normal(0.0, 0.02), 0.0, 1.0))
                row[kk] = (c - 0.5) / rtp.SH_C0
            row["opacity"] = ALPHA85
            row["scale_0"] = S_XY
            row["scale_1"] = S_Y
            row["scale_2"] = S_XY
            row["rot_0"] = 1.0
            for k in v.dtype.names:
                new_rows[k].append(row[k])
        n_fix["in" if inb else "out"] += 1

    print(f"目标柱 {len(targets)}: 带内 {n_fix['in']} 带外 {n_fix['out']}，"
          f"新增盖片 {len(new_rows['x']):,}")
    # 写出修复 PLY（原高斯全部保留，盖片追加在尾部）
    out_path = run / "gaussians_scene_ringfix.ply"
    out = np.empty(len(v) + len(new_rows[v.dtype.names[0]]), dtype=v.dtype)
    out[: len(v)] = v
    off = len(v)
    for k in v.dtype.names:
        out[k][off:] = np.asarray(new_rows[k], dtype=out[k].dtype)
    import plyfile
    el = plyfile.PlyElement.describe(out, "vertex")
    plyfile.PlyData([el], text=False).write(str(out_path))
    print(f"修复 PLY → {out_path}（{len(out):,} 高斯）")
    rtp.render_ply(str(out_path), str(run / "previews_ringfix"), res=800,
                   views="top,oblique", world_y_up=True)


if __name__ == "__main__":
    main()
