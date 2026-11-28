#!/usr/bin/env python3
"""SDEdit 基底引导供体探针（v9 续）：

1. SS 编码器往返自检：带形薄板占用 → encode → decode → 占据 IoU；
2. t_start ∈ {0.5, 0.65, 0.8} 各 1 供体概念 SS（SDEdit 半噪声启动），
   测单供体带内生长柱占比（基线 ~40%）与带内柱命中。

用法：
    python scripts/probe_sdedit_slab.py --t-starts 0.5,0.65,0.8
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

SS_ENC = "/root/gpufree-data/models/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-starts", default="0.5,0.65,0.8")
    ap.add_argument("--slab-z", default="26,30")
    ap.add_argument("--seed", type=int, default=1042)
    args = ap.parse_args()

    from core import _env  # noqa
    import torch
    from core.k_cond_sampler import stack_conds
    from core.anchorworld.window_morph import build_window_plan
    from core.trellis_text import load_trellis_text_pipeline
    from core.anchorworld.world_multidiffusion import sample_ss_world_multidiffusion
    from core.topo_field import skeleton_distance_weights
    from core.topo_compose import band_slab_occupancy, band_growth_coverage

    pipeline = load_trellis_text_pipeline()
    dev = pipeline.device

    from trellis.models import from_pretrained

    enc = from_pretrained(SS_ENC).to(dev).eval()
    print("[probe] SS encoder loaded:", SS_ENC.split("/")[-1])

    # 带场（与 compose/SMC 同一场）
    gx, gy = np.meshgrid(np.arange(192), np.arange(192), indexing="ij")
    planar = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64) / 64.0
    w_grid = skeleton_distance_weights(
        "assets/topology_maps/random_road_map_rot180.png", "black", planar,
        extent=3.0, flip_y=True, half_width=3.5, shoulder=2.0,
    ).reshape(192, 192)

    z0, z1 = (int(v) for v in args.slab_z.split(","))
    slab = band_slab_occupancy(w_grid, z_lo=z0, z_hi=z1)  # [192,192,64] bool
    print(f"[probe] slab occupancy: {int(slab.sum())} voxels, z=[{z0},{z1})")

    # ── 往返自检：encode → decode → IoU ────────────────────────────────────
    with torch.no_grad():
        occ_in = torch.as_tensor(slab, device=dev, dtype=torch.float32)[None, None]
        z_slab = enc(occ_in)  # [1,8,48,48,16]
        print(f"[probe] encoded latent {tuple(z_slab.shape)}")
        logits = pipeline.models["sparse_structure_decoder"](z_slab)
        occ_out = (logits > 0)[0, 0].cpu().numpy()
    inter = int((occ_out & slab).sum())
    union = int((occ_out | slab).sum())
    recon = inter / max(int(slab.sum()), 1)
    print(
        f"[probe] roundtrip: recon_of_slab={recon:.3f} IoU={inter / max(union, 1):.3f} "
        f"decoded={int(occ_out.sum())}"
    )

    # ── SDEdit 概念 SS：t_start 扫描 ───────────────────────────────────────
    wall_prompt = (
        "A long continuous ancient city defensive wall seen from directly overhead, "
        "tall weathered gray stone and brick wall with crenellated battlements, a single "
        "connected fortified wall with occasional guard towers, aerial top-down view on flat ground"
    )
    cc = pipeline.get_cond([wall_prompt])
    _, wins = build_window_plan(5, 5, window_size=64, overlap_ratio=0.5)
    r_merged = stack_conds(
        [{"cond": cc["cond"].to(dev), "neg_cond": cc["neg_cond"].to(dev)}] * 2
    )
    r_ot = [cc["cond"].to(dev)] * len(wins)

    def w_of(cd):
        p = cd[:, 1:3].double().cpu().numpy() / 64.0
        return skeleton_distance_weights(
            "assets/topology_maps/random_road_map_rot180.png", "black", p,
            extent=3.0, flip_y=True, half_width=3.5, shoulder=2.0,
        )

    for t_start in [float(v) for v in args.t_starts.split(",")]:
        coords, vox, zs = sample_ss_world_multidiffusion(
            pipeline, r_merged, wins, (192, 192, 64),
            [[0.0, 0.0], [3.0, 3.0]], 1.25, steps=25, cfg_strength=7.5,
            cfg_interval=(0.5, 0.95), rescale_t=3.0, voxel_to_world=1 / 64,
            seed=args.seed, cond_fusion="ot", window_ot_conds=r_ot,
            filament_guide=None,
            sdedit={"z_init": z_slab, "t_start": t_start},
        )
        m = band_growth_coverage(
            coords, w_of(coords), grid_shape=(192, 192),
            ground_pct=15.0, smooth_k=5, min_growth=4.0,
        )
        # 生长是否被钉在带上：带内生长柱占全部生长柱的比例 + 带内连通性
        from scipy.ndimage import label as _label
        from core.topo_compose import grown_column_grid
        grown = grown_column_grid(
            coords.cpu().numpy(), (192, 192), ground_pct=15.0, smooth_k=5,
            min_growth=4.0,
        )
        band = w_grid > 0.5
        share = float((grown & band).sum() / max(int(grown.sum()), 1))
        gl, ng = _label(grown & band, structure=np.ones((3, 3), int))
        gs = np.bincount(gl.ravel())[1:] if ng else np.array([0])
        torch.save(coords.cpu(), f"outputs/probe_sdedit_t{t_start}_coords.pt")
        print(
            f"[probe] t={t_start} 生长柱带内占比={share:.2f} "
            f"带内连通段={ng} 最大段={int(gs.max()) if ng else 0}"
        )
        # 薄板被 p15 识别为地面后，板上应无"板层鬼影"：带内柱底≈地面
        zc = coords[:, 3].cpu().numpy()
        wc = w_of(coords)
        band_z = zc[wc > 0.5]
        print(
            f"[probe] t_start={t_start}: N={coords.shape[0]} "
            f"band growth coverage={m['coverage']:.3f} "
            f"({m['n_grown']}/{m['n_band_cols']}) "
            f"h_max p50={m['h_max_median']:.1f} p90={m['h_max_p90']:.1f} "
            f"band z p10={np.percentile(band_z, 10):.0f} p50={np.percentile(band_z, 50):.0f}"
        )
        del vox, zs
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
