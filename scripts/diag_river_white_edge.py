#!/usr/bin/env python3
"""demo4_river 白边成分定位（测量定性，步骤一）。

把 gaussians_scene.ply 的亮白高斯映射回体素网格，按与切割面/环境柱的几何关系分类：
  (a) 地壳水平截断面（cut 暴露的平顶，env 柱顶被截）
  (b) 森林断桩（env 柱被截且原为高柱：树）
  (c) 垂直岸壁面（未截柱、邻接被截柱、z 高于邻柱 cut 的侧壁）
并报告 w 分布、骨架段归属、环境（城/林）与量级。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from core.topo_compose import (  # noqa: E402
    band_paths,
    estimate_ground_map,
    _smooth_base_surface,
)
from core.topo_field import skeleton_distance_weights  # noqa: E402

RUN = _ROOT / "outputs/demo4_river_seed42"
cfg = json.loads((RUN / "config.json").read_text())
fil = cfg["filaments"]
geo = fil["geo"]

# ── w_map（与管线同构）──────────────────────────────────────────────
P0 = P1 = 192
gx, gy = np.meshgrid(np.arange(P0), np.arange(P1), indexing="ij")
planar = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=1).astype(np.float64)
planar = planar / 64.0  # voxel_to_world = tile_span/window_size = 1/64（extent=3.0/192 体素）
cls0 = fil["classes"][0]
w = skeleton_distance_weights(
    fil["image"], cls0.get("color", "black"), planar,
    extent=3.0, flip_y=bool(fil.get("flip_y", True)),
    half_width=float(fil["half_width"]), shoulder=float(fil.get("shoulder", 2.0)),
    color_tol=float(fil.get("color_tol", 0.25)),
).reshape(P0, P1) ** float(fil.get("w_power", 1.0))

# ── 几何：env / composed / 切割面 ───────────────────────────────────
env = torch.load(RUN / "cache/world_coords_env.pt", map_location="cpu", weights_only=True).numpy()
comp = torch.load(RUN / "cache/world_coords.pt", map_location="cpu", weights_only=True).numpy()
prov = torch.load(RUN / "cache/provenance_map.pt", map_location="cpu", weights_only=False)
prov = np.asarray(prov)

gpct = float(geo.get("ground_pct", 15.0))
smk = int(geo.get("smooth_k", 5))
g_env = estimate_ground_map(env, (P0, P1), ground_pct=gpct, smooth_k=smk)
band = w > 0.5
paths = band_paths(band)
B = _smooth_base_surface(g_env, paths, band, smooth_win=9)
delta = 1.0  # demo4_river 实测 δ
surf_base = B - delta

env_top = np.full((P0, P1), -np.inf)
np.maximum.at(env_top, (env[:, 1], env[:, 2]), env[:, 3].astype(np.float64))
comp_top = np.full((P0, P1), -np.inf)
np.maximum.at(comp_top, (comp[:, 1], comp[:, 2]), comp[:, 3].astype(np.float64))
cut = np.nan_to_num(w * surf_base + (1.0 - w) * env_top, nan=np.inf)
trunc_grid = np.nan_to_num(env_top, nan=-np.inf) > np.nan_to_num(cut, nan=np.inf) + 0.5

# ── PLY 亮白高斯 → 体素 ──────────────────────────────────────────────
ply = PlyData.read(RUN / "gaussians_scene.ply")
v = ply["vertex"].data
rgb = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1) * 0.2820948 + 0.5
rgb = np.clip(rgb, 0, 1)
mx, mn = rgb.max(axis=1), rgb.min(axis=1)
bright = (mx > 0.85) & ((mx - mn) < 0.10)
print(f"[diag] gaussians={rgb.shape[0]} bright={int(bright.sum())}")

# PLY → voxel：局部坐标居中 [-0.5,0.5] → 体素需 +32（0.5*64）
vx = np.clip(np.rint(np.asarray(v["x"]) * 64 + 32).astype(int), 0, P0 - 1)
vy = np.clip(np.rint(-np.asarray(v["z"]) * 64 + 32).astype(int), 0, P1 - 1)
vz = np.clip(np.rint(np.asarray(v["y"]) * 64 + 32).astype(int), 0, 63)  # 竖直不取负（实测校准：frac(d<=0)=0.94）
bi = bright
print(f"[diag] bright 映射后 w 分布: in_core(w>0.5)={int((w[vx[bi], vy[bi]] > 0.5).sum())} "
      f"edge(0<w<=0.5)={int(((w[vx[bi], vy[bi]] > 0) & (w[vx[bi], vy[bi]] <= 0.5)).sum())} "
      f"out(w=0)={int((w[vx[bi], vy[bi]] <= 0).sum())}")

# ── 分类 ────────────────────────────────────────────────────────────
Z64 = 64
is_concept = prov[vx[bi], vy[bi], vz[bi]] >= 0
ct = comp_top[vx[bi], vy[bi]]
et = env_top[vx[bi], vy[bi]]
ge = g_env[vx[bi], vy[bi]]
cu = cut[vx[bi], vy[bi]]
zz = vz[bi].astype(np.float64)

truncated = et > cu + 0.5          # env 柱被切（原柱顶高于切平面）
on_cut_face = truncated & (np.abs(zz - ct) <= 2.0) & (np.abs(ct - cu) <= 1.5) & (zz >= ge - 1)
tall_env = (et - ge) > 8.0         # 原柱为高柱（树/建筑）

# 垂直岸壁：自身柱未被切，但 4 邻有被切柱，且 z 高于该邻柱 cut 的侧壁
cut_col_pad = np.zeros((P0, P1), bool)
for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
    cut_col_pad |= np.roll(np.roll(trunc_grid, dx, 0), dy, 1)
cliff = (~truncated) & cut_col_pad[vx[bi], vy[bi]] & (zz > (w[vx[bi], vy[bi]] * surf_base[vx[bi], vy[bi]]
        + (1 - w[vx[bi], vy[bi]]) * et - 8)) & (zz > ge)

cat_a = (~is_concept) & on_cut_face & (~tall_env)          # 地壳平顶截面
cat_b = (~is_concept) & on_cut_face & tall_env              # 森林断桩
cat_c = (~is_concept) & (~on_cut_face) & cliff              # 垂直岸壁
cat_con = is_concept                                        # 概念体素发白
cat_o = (~is_concept) & (~on_cut_face) & (~cliff)           # 其它
tot = max(int(bi.sum()), 1)
for name, m in [("(a) 地壳水平截断面", cat_a), ("(b) 森林断桩/高柱截面", cat_b),
                ("(c) 垂直岸壁面", cat_c), ("概念体素发白", cat_con), ("其它/未归类", cat_o)]:
    xs, ys, zs = vx[bi][m], vy[bi][m], vz[bi][m]
    if xs.size == 0:
        print(f"{name}: 0"); continue
    wv = w[xs, ys]
    # 环境归属：离城(0,0)/林(4,4)锚的网格距离（锚在 5×5 网格 → 体素*5/192）
    dc = np.hypot(xs * 5 / P0 - 0, ys * 5 / P1 - 0)
    df = np.hypot(xs * 5 / P0 - 4, ys * 5 / P1 - 4)
    env_kind = np.where(df < dc, "forest", "city")
    # 骨架段归属：最近骨架路径点所在 path 序号
    skel_pts = [(pi, p) for pi, path in enumerate(paths) for p in path]
    seg_hist: dict[int, int] = {}
    if skel_pts:
        sa = np.array([[pi, p[0], p[1]] for pi, p in skel_pts])
        # 采样至多 2000 个白点做归属统计
        idx = np.random.default_rng(0).choice(xs.size, min(2000, xs.size), replace=False)
        for i in idx:
            d = (sa[:, 1] - xs[i]) ** 2 + (sa[:, 2] - ys[i]) ** 2
            seg_hist[int(sa[d.argmin(), 0])] = seg_hist.get(int(sa[d.argmin(), 0]), 0) + 1
    top3 = sorted(seg_hist.items(), key=lambda kv: -kv[1])[:3]
    print(f"{name}: {int(m.sum())} ({m.sum()/tot*100:.1f}%) | "
          f"w 均值={wv.mean():.2f} | z 中位={np.median(zs):.0f} | "
          f"forest={int((env_kind=='forest').sum())} city={int((env_kind=='city').sum())} | "
          f"骨架段 top3={top3} (共{len(paths)}段, 段长={[len(p) for p in paths[:5]]}...)")

# 未归类细看
if cat_o.any():
    xs, ys, zs = vx[bi][cat_o], vy[bi][cat_o], vz[bi][cat_o]
    print(f"[其它] w>0 占 {int((w[xs,ys]>0).sum())}, et-ct 中位={np.median(env_top[xs,ys]-comp_top[xs,ys]):.0f}, "
          f"z-ge 中位={np.median(zs-g_env[xs,ys]):.0f}")

# 全图 bright 的平面热力（按 8×8 分箱，看白边聚集区）
H = np.zeros((24, 24))
np.add.at(H, (vy[bi] * 24 // P1, vx[bi] * 24 // P0), 1)
print("[bright 平面分布 24×24，行=iy 高→低]")
for r in H[::-1]:
    print(" ".join(f"{int(c):4d}" for c in r))
