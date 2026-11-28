#!/usr/bin/env python3
"""生成 K 个独立概念 SS 世界（供体），缓存到目标 run 的 cache/ 供 union compose 复用。

用法：
    python scripts/gen_concept_donors.py --config configs/anchorworld_5x5_geocompose_wall_v8a_union.json \
        --out-cache outputs/aw_geocompose_wall_union_seed42/cache --k 8 --seed 42

每供体 seed = seed+1000+fi*10000+i*7919（fi=类序号，i=供体序号；fi=0 时即 v5a 的
lad2 种子梯），纯概念 prompt、无 cond_mix、无 SMC。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-cache", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--repaint-thick", type=int, default=0,
                    help=">0 → donor 1..k−1 用 RePaint 硬约束基底供体（板厚，体素）；"
                         "donor 0 恒为 plain 探针（测量/生成分离）。缓存名与管线"
                         "_ensure_donors 一致：ss_class_<name>_donor<i>_coords.pt /"
                         " ss_class_<name>_donor<i>_rp<thick>_coords.pt")
    args = ap.parse_args()

    from core import _env  # noqa
    import numpy as np
    import torch
    import torch.nn.functional as F
    from core.k_cond_sampler import stack_conds
    from core.anchorworld.window_morph import build_window_plan
    from core.trellis_text import load_trellis_text_pipeline
    from core.anchorworld.world_multidiffusion import sample_ss_world_multidiffusion

    cfg = json.loads(Path(args.config).read_text())
    morph = cfg.get("morphing", {})
    seed = int(args.seed if args.seed is not None else morph.get("seed", 42))
    grid = cfg["grid"]
    _, wins = build_window_plan(grid["w"], grid["h"], window_size=64, overlap_ratio=0.5)
    world_voxel = (int((grid["w"] - 1) * 32 + 64),) * 2 + (64,)

    pipeline = load_trellis_text_pipeline()
    dev = pipeline.device
    os.makedirs(args.out_cache, exist_ok=True)

    fil_cfg = cfg.get("filaments", {})

    def _repaint_sdedit(cls):
        """与管线 world_multidiffusion._repaint_sdedit 同口径：带形薄板占用
        经 SS VAE 编码（带场取自本配置 filaments.image，不再硬编码地图）。"""
        from trellis.models import from_pretrained
        from core.topo_field import skeleton_distance_weights
        from core.topo_compose import band_slab_occupancy

        if float(fil_cfg.get("half_width", 0.0)) <= 0.0:
            raise ValueError(
                "repaint 供体仅支持 skeleton 带场（filaments.half_width>0）"
            )
        gx, gy = np.meshgrid(
            np.arange(world_voxel[0]), np.arange(world_voxel[1]), indexing="ij"
        )
        planar = (
            np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64) / 64.0
        )
        w_grid = skeleton_distance_weights(
            fil_cfg["image"],
            cls.get("color", "black"),
            planar,
            extent=max(world_voxel[0], world_voxel[1]) / 64.0,
            flip_y=bool(fil_cfg.get("flip_y", True)),
            half_width=float(fil_cfg["half_width"]),
            shoulder=float(fil_cfg.get("shoulder", 2.0)),
            color_tol=float(fil_cfg.get("color_tol", 0.25)),
        ).reshape(world_voxel[0], world_voxel[1])
        slab = band_slab_occupancy(w_grid, z_lo=26, z_hi=26 + args.repaint_thick)
        enc = from_pretrained(
            "/root/gpufree-data/models/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16"
        ).to(dev).eval()
        with torch.no_grad():
            occ_in = torch.as_tensor(slab, device=dev, dtype=torch.float32)[None, None]
            z_slab = enc(occ_in)
            mask = F.max_pool3d(occ_in, kernel_size=4, stride=4) > 0.5
        print(f"[donor] repaint slab class={cls['name']} "
              f"thick={args.repaint_thick} mask cells={int(mask.sum())}")
        return {"mode": "repaint", "z_init": z_slab, "mask": mask, "t_start": 1.0}

    repaint = _repaint_sdedit if args.repaint_thick > 0 else None

    for fi, cls in enumerate(cfg["filaments"]["classes"]):
        cc = pipeline.get_cond([cls["prompt"]])
        r_merged = stack_conds(
            [{"cond": cc["cond"].to(dev), "neg_cond": cc["neg_cond"].to(dev)}] * 2
        )
        r_ot = [cc["cond"].to(dev)] * len(wins)
        for i in range(args.k):
            seed_v = seed + 1000 + fi * 10000 + i * 7919
            # 命名与管线 _ensure_donors 逐字节一致：donor 0 = plain 探针，
            # 1..k−1 = _rp{thick}（repaint 供体仅抬高型 assemble 路径用）。
            use_rp = repaint is not None and i > 0
            tag = f"_rp{args.repaint_thick}" if use_rp else ""
            out = os.path.join(
                args.out_cache, f"ss_class_{cls['name']}_donor{i}{tag}_coords.pt"
            )
            if os.path.isfile(out):
                print(f"[donor] {cls['name']}#{i} cached: {out}")
                continue
            coords, vox, zs = sample_ss_world_multidiffusion(
                pipeline, r_merged, wins, world_voxel,
                [[0.0, 0.0], [3.0, 3.0]], 1.25,
                steps=int(morph.get("sparse_structure_steps", 25)),
                cfg_strength=float(morph.get("cfg_strength", 7.5)),
                cfg_interval=tuple(morph.get("cfg_interval", (0.5, 0.95))),
                rescale_t=float(morph.get("rescale_t", 3.0)),
                voxel_to_world=1 / 64, seed=seed_v,
                cond_fusion="ot", window_ot_conds=r_ot, filament_guide=None,
                sdedit=repaint(cls) if use_rp else None,
            )
            torch.save(coords.detach().cpu(), out)
            print(f"[donor] {cls['name']}#{i} seed={seed_v} N={coords.shape[0]} → {out}")
            del vox, zs
            import gc
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
