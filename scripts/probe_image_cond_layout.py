#!/usr/bin/env python3
"""方案 B 探针：图像条件（DINOv2 patch token）能否绑定布局？

假设：图像 patch token 空间锚定，生成结构的布局跟随输入图像；若成立，
把 topo 带场渲染成俯瞰图作为条件即可让概念物体沿图生长。

判决指标：带内生长柱占比（文本条件基线 ~40%；门槛 ≥70% 视为绑定成立）。
辅证：生长柱带内占比（生长有多少落在带上；基线 ~34%）。

试 3 种渲染风格（图像模型是物体中心视角训练，俯瞰地图是 OOD，多看几种）：
  A 线稿原图（白底黑带 = 原始地图）/ B 伪实景（绿地灰带）/ C 反相（黑底白带）
每风格 2 种子（42, 1042）。

用法：
    python scripts/probe_image_cond_layout.py [--seeds 42,1042]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

MAP = "assets/topology_maps/random_road_map_rot180.png"


def _band_mask(tol=0.25):
    arr = np.asarray(Image.open(_ROOT / MAP).convert("RGB"), dtype=np.float64) / 255.0
    return np.mean(np.abs(arr), axis=-1) <= tol  # 黑带


def _render_styles():
    band = _band_mask()
    h, w = band.shape
    styles = {}
    # A：原始线稿（白底黑带）
    a = np.ones((h, w, 3), dtype=np.uint8) * 255
    a[band] = 0
    styles["A_ink"] = a
    # B：伪实景俯瞰（绿地 + 灰白带）
    rng = np.random.default_rng(0)
    b = np.zeros((h, w, 3), dtype=np.uint8)
    b[..., 0] = 90; b[..., 1] = 140; b[..., 2] = 70   # 草地绿
    noise = rng.normal(0, 8, (h, w, 1)).astype(np.int64)
    b = np.clip(b.astype(np.int64) + noise, 0, 255).astype(np.uint8)
    b[band] = (150, 145, 135)  # 灰白带（石墙色）
    styles["B_aerial"] = b
    # C：反相（黑底白带）
    c = np.zeros((h, w, 3), dtype=np.uint8)
    c[band] = 255
    styles["C_invert"] = c
    return styles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,1042")
    args = ap.parse_args()

    from core import _env  # noqa
    import torch
    from trellis.pipelines import TrellisImageTo3DPipeline  # type: ignore
    from core.k_cond_sampler import stack_conds
    from core.anchorworld.window_morph import build_window_plan
    from core.anchorworld.world_multidiffusion import sample_ss_world_multidiffusion
    from core.topo_field import skeleton_distance_weights
    from core.topo_compose import band_growth_coverage, grown_column_grid

    print("[probe] loading TRELLIS image pipeline ...")
    repo = _env.resolve_trellis_repo()
    pipeline = TrellisImageTo3DPipeline.from_pretrained(repo)
    pipeline.cuda()
    dev = pipeline.device

    _, wins = build_window_plan(5, 5, window_size=64, overlap_ratio=0.5)

    def w_of(cd):
        p = cd[:, 1:3].double().cpu().numpy() / 64.0
        return skeleton_distance_weights(
            str(_ROOT / MAP), "black", p,
            extent=3.0, flip_y=True, half_width=3.5, shoulder=2.0,
        )

    band_grid = None
    for style_name, img_arr in _render_styles().items():
        img_path = Path(f"outputs/probe_imgcond_{style_name}.png")
        Image.fromarray(img_arr).save(img_path)
        img = Image.open(img_path).convert("RGBA")
        img_pre = pipeline.preprocess_image(img)
        cond = pipeline.get_cond([img_pre])
        cc, cn = cond["cond"].to(dev), cond["neg_cond"].to(dev)
        merged = stack_conds([{"cond": cc, "neg_cond": cn}] * 2)
        ot = [cc] * len(wins)
        for seed in [int(s) for s in args.seeds.split(",")]:
            coords, vox, zs = sample_ss_world_multidiffusion(
                pipeline, merged, wins, (192, 192, 64),
                [[0.0, 0.0], [3.0, 3.0]], 1.25, steps=25, cfg_strength=7.5,
                cfg_interval=(0.5, 0.95), rescale_t=3.0, voxel_to_world=1 / 64,
                seed=seed, cond_fusion="ot", window_ot_conds=ot,
                filament_guide=None,
            )
            m = band_growth_coverage(
                coords, w_of(coords), grid_shape=(192, 192),
                ground_pct=15.0, smooth_k=5, min_growth=4.0,
            )
            if band_grid is None:
                gx, gy = np.meshgrid(np.arange(192), np.arange(192), indexing="ij")
                planar = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64) / 64.0
                band_grid = skeleton_distance_weights(
                    str(_ROOT / MAP), "black", planar,
                    extent=3.0, flip_y=True, half_width=3.5, shoulder=2.0,
                ).reshape(192, 192) > 0.5
            grown = grown_column_grid(
                coords.cpu().numpy(), (192, 192), ground_pct=15.0, smooth_k=5,
                min_growth=4.0,
            )
            share = float((grown & band_grid).sum() / max(int(grown.sum()), 1))
            torch.save(coords.cpu(), f"outputs/probe_imgcond_{style_name}_s{seed}_coords.pt")
            print(
                f"[probe] {style_name} seed={seed}: N={coords.shape[0]} "
                f"带内生长覆盖={m['coverage']:.3f} 生长柱带内占比={share:.3f}"
            )
            del vox, zs
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
