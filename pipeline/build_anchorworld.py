"""
build_anchorworld —— AnchorWorld CLI.

基线用法见 开发/AnchorWorld协作手册.md 文首。解释器：/opt/conda/envs/smw/bin/python

    python -m pipeline.build_anchorworld \\
        --config configs/anchorworld_5x5_four_corners_daycity_desert_forest_village_blend.json \\
        --out outputs/aw_daycity_four_thin

四角配方带 morphing.seed_tournament 时，未传 --seed 会自动多 seed 粗筛（8 步 SLAT）
并只对前两名跑满，结果写到 --out。调试单次加 --seed 42。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from core import _env  # noqa: F401


def _load_config(config_path: str) -> dict:
    with open(config_path) as f:
        cfg = json.load(f)
    if "grid" not in cfg or "w" not in cfg["grid"] or "h" not in cfg["grid"]:
        raise ValueError("config 缺 grid.w / grid.h")
    if "anchors" not in cfg or len(cfg["anchors"]) < 1:
        raise ValueError("config 至少要 1 个 anchor")
    ids = [a["id"] for a in cfg["anchors"]]
    if len(set(ids)) != len(ids):
        raise ValueError("anchor id 重复")
    W, H = cfg["grid"]["w"], cfg["grid"]["h"]
    for a in cfg["anchors"]:
        if "image" not in a and "prompt" not in a:
            raise ValueError(f"anchor {a['id']} 缺 image 或 prompt")
        x, y = a["position"]
        if not (0 <= x < W and 0 <= y < H):
            raise ValueError(f"anchor {a['id']} position {a['position']} 越界")
    return cfg


def _resolve_rel(path: str, config_dir: str, proj_root: str) -> str:
    if os.path.isabs(path):
        return path
    cand = os.path.join(config_dir, path)
    if os.path.exists(cand):
        return cand
    return os.path.join(proj_root, path)


def _cond_mode(cfg: dict) -> str:
    """image | text | auto — auto: all-prompt → text, else image."""
    mode = str(cfg.get("anchorworld", {}).get("cond_mode", "auto")).lower()
    anchors = cfg["anchors"]
    has_prompt = any("prompt" in a for a in anchors)
    has_image = any("image" in a for a in anchors)
    if mode == "auto":
        if has_prompt and not has_image:
            return "text"
        return "image"
    if mode == "text" and has_image and not has_prompt:
        return "image"
    return mode


def _resolve_text_anchors(cfg: dict, out_dir: str) -> list[dict]:
    """Text anchors: keep prompts, write preview cards under anchors/."""
    from core.anchor_encoder import _prompt_preview_image

    anchors_out = os.path.join(out_dir, "anchors")
    os.makedirs(anchors_out, exist_ok=True)
    resolved = []
    for a in cfg["anchors"]:
        entry = dict(a)
        prompt = a.get("prompt") or a.get("text")
        if not prompt:
            raise ValueError(f"anchor {a['id']} 需要 prompt（cond_mode=text）")
        card = _prompt_preview_image(prompt, a.get("label", a["id"]))
        dst = os.path.join(anchors_out, f"{a['id']}.png")
        card.save(dst)
        entry["prompt"] = prompt
        resolved.append(entry)
        print(f"[anchorworld] text anchor {a['id']}: {prompt[:80]}...")
    return resolved


def _resolve_anchor_images(cfg: dict, out_dir: str, config_dir: str, seed: int) -> list[dict]:
    from PIL import Image

    proj_root = os.path.abspath(os.path.join(config_dir, ".."))
    anchors_out = os.path.join(out_dir, "anchors")
    os.makedirs(anchors_out, exist_ok=True)

    ag_cfg = cfg.get("anchor_generator", {})
    raw_prompt = bool(ag_cfg.get("raw_prompt", False))
    gen_w = int(ag_cfg.get("width", 512))
    gen_h = int(ag_cfg.get("height", 512))

    control_ref_map = None
    if cfg.get("control_reference"):
        ctrl_ref_path = _resolve_rel(cfg["control_reference"], config_dir, proj_root)
        if any("prompt" in a for a in cfg["anchors"]):
            from core.anchor_generator import extract_control_map

            control_ref_map = extract_control_map(
                ctrl_ref_path, control_type=cfg.get("control_type", "depth")
            )
            os.makedirs(os.path.join(out_dir, "debug"), exist_ok=True)
            control_ref_map.save(os.path.join(out_dir, "debug", "control_map.png"))

    resolved = []
    for a in cfg["anchors"]:
        entry = dict(a)
        if "image" in a:
            src = _resolve_rel(a["image"], config_dir, proj_root)
            if not os.path.exists(src):
                raise FileNotFoundError(src)
            img = Image.open(src)
            dst = os.path.join(anchors_out, f"{a['id']}.png")
            img.save(dst)
            entry["image"] = dst
        elif "prompt" in a:
            dst = os.path.join(anchors_out, f"{a['id']}.png")
            if os.path.isfile(dst):
                print(f"[anchorworld] reuse generated anchor {a['id']} → {dst}")
                entry["image"] = dst
                resolved.append(entry)
                continue
            from core.anchor_generator import generate_anchor_image

            img = generate_anchor_image(
                prompt=a["prompt"],
                style_label=a.get("label", a["id"]),
                control_reference=control_ref_map,
                control_type=cfg.get("control_type", "depth"),
                seed=seed + hash(a["id"]) % 10000,
                width=gen_w,
                height=gen_h,
                raw_prompt=raw_prompt,
                num_steps=int(ag_cfg.get("num_steps", 25)),
                guidance_scale=float(ag_cfg.get("guidance_scale", 3.5)),
                model_id=str(ag_cfg.get("model_id", "black-forest-labs/FLUX.1-dev")),
                controlnet_id=str(
                    ag_cfg.get(
                        "controlnet_id",
                        "Shakker-Labs/FLUX.1-dev-ControlNet-Depth",
                    )
                ),
            )
            dst = os.path.join(anchors_out, f"{a['id']}.png")
            if img.mode != "RGBA":
                img = img.convert("RGBA")
            alpha = img.split()[3]
            alpha = alpha.point(lambda _: 254)
            img.putalpha(alpha)
            img.save(dst)
            entry["image"] = dst
            print(f"[anchorworld] generated anchor {a['id']} from prompt → {dst}")
        else:
            raise ValueError(f"anchor {a['id']} 需要 image 或 prompt")
        resolved.append(entry)
    return resolved


def _write_debug_plan(
    out_dir: str,
    world,
    windows,
    anchor_ids,
    planar,
    weights_preview,
    *,
    cond_fusion: str | None = None,
    decode_mode: str | None = None,
) -> None:
    debug = os.path.join(out_dir, "debug")
    os.makedirs(debug, exist_ok=True)
    plan = {
        "world_size": list(world),
        "num_windows": len(windows),
        "cond_fusion": cond_fusion,
        "decode_mode": decode_mode,
        "windows": [
            {
                "index": w.index,
                "origin": list(w.origin),
                "center": list(w.center),
                "grid_index": list(w.grid_index),
            }
            for w in windows
        ],
        "anchors": {
            aid: {"planar": list(planar[i])}
            for i, aid in enumerate(anchor_ids)
        },
        "window_center_weights": weights_preview,
    }
    with open(os.path.join(debug, "anchorworld_plan.json"), "w") as f:
        json.dump(plan, f, indent=2)


def resolve_seed_tournament(
    cfg: dict,
    *,
    seed: int | None,
    seeds: str | None,
    screen_slat_steps: int | None,
    screen_top_k: int | None,
) -> dict | None:
    """Multi-seed delivery plan.

    An explicit ``seed`` is a one-shot debug run and skips the tournament.
    Otherwise CLI ``seeds`` wins, then ``morphing.seed_tournament`` in the config.
    """
    if seed is not None:
        return None
    raw = seeds
    block = (cfg.get("morphing") or {}).get("seed_tournament")
    if raw is None and isinstance(block, dict):
        listed = block.get("seeds")
        if listed:
            raw = ",".join(str(int(s)) for s in listed)
    if raw is None or str(raw).strip() in ("", "none", "off"):
        return None
    seed_list = [int(x) for x in str(raw).replace(" ", "").split(",") if x]
    if len(seed_list) < 2:
        return None
    block = block if isinstance(block, dict) else {}
    steps = screen_slat_steps
    if steps is None:
        steps = int(block.get("screen_slat_steps", 8))
    top_k = screen_top_k
    if top_k is None:
        top_k = int(block.get("screen_top_k", 2))
    return {
        "seeds": seed_list,
        "screen_slat_steps": int(steps),
        "screen_top_k": int(top_k),
    }


def main(
    config: str,
    out: str,
    seed: int | None = None,
    seeds: str | None = None,
    screen_slat_steps: int | None = None,
    screen_top_k: int | None = None,
    view: bool = False,
    encode_solo: bool = False,
    dry_run: bool = False,
) -> str:
    from core.anchorworld.anchor_weights import anchor_gaussian_weights, anchor_index_for_window
    from core.anchorworld.overlap_blend import fuse_overlapping_window_plys
    from core.anchorworld.window_morph import (
        anchors_to_planar_world,
        build_window_plan,
        run_window_morphing,
    )
    from core.anchorworld.window_grid import build_overlapping_windows

    t_start = time.perf_counter()
    config_dir = os.path.dirname(os.path.abspath(config))
    cfg = _load_config(config)
    tour = None if dry_run else resolve_seed_tournament(
        cfg,
        seed=seed,
        seeds=seeds,
        screen_slat_steps=screen_slat_steps,
        screen_top_k=screen_top_k,
    )
    if tour is not None:
        from scripts.run_seed_tournament import run_tournament

        print(
            f"[anchorworld] seed tournament seeds={tour['seeds']} "
            f"screen_slat_steps={tour['screen_slat_steps']} "
            f"top_k={tour['screen_top_k']} → {out}"
        )
        print("[anchorworld] pass --seed N to run one seed instead")
        return run_tournament(
            config=os.path.abspath(config),
            out_prefix=os.path.abspath(out) + "_cand",
            seeds=tour["seeds"],
            keep_name=os.path.abspath(out),
            screen_slat_steps=tour["screen_slat_steps"],
            screen_top_k=tour["screen_top_k"],
            python=sys.executable,
        )

    out_dir = os.path.abspath(out)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "debug"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "cache"), exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    aw = cfg.get("anchorworld", {})
    morph_cfg = cfg.get("morphing", {})
    # Stamp method tags early so Lab can show blend/ot + decode while the run is live.
    method_stamp = {
        "cond_fusion": str(morph_cfg.get("cond_fusion", "blend")).lower(),
        "decode_mode": str(morph_cfg.get("decode_mode", "voronoi")).lower(),
        "cond_mode": None,  # filled below after resolve
        "fusion_mode": str(aw.get("fusion_mode", "latent")).lower(),
        "grid": {"w": cfg["grid"]["w"], "h": cfg["grid"]["h"]},
        "seed": int(seed if seed is not None else morph_cfg.get("seed", 42)),
    }
    with open(os.path.join(out_dir, "debug", "method.json"), "w") as f:
        json.dump(method_stamp, f, indent=2)

    window_size = int(aw.get("window_size", 64))
    overlap_ratio = float(aw.get("overlap_ratio", 0.5))
    sigma = float(aw.get("sigma", 48.0))  # voxel units (~0.75 window)
    weight_mode = str(aw.get("weight_mode", "spatial"))  # spatial|center (legacy MVP)
    # latent = strict Eq.2–4 shared-world Multidiffusion; decode = MVP per-window + PLY blend
    fusion_mode = str(aw.get("fusion_mode", "latent"))
    tile_span = float(aw.get("tile_span", 1.0))
    voxel_to_world = float(aw.get("voxel_to_world", tile_span / window_size))

    run_seed = int(seed if seed is not None else morph_cfg.get("seed", 42))
    one_hot_at_anchors = bool(morph_cfg.get("one_hot_at_anchors", False))

    W, H = cfg["grid"]["w"], cfg["grid"]["h"]
    world, windows = build_window_plan(W, H, window_size=window_size, overlap_ratio=overlap_ratio)

    # border_pad（体素，需为窗 stride 的整数倍）：平面外扩世界一圈再布窗，
    # 让原世界边缘体素也获得完整的 4 窗投票（多维扩散融合在边界只有 1~2
    # 票，latent 方差大 → 边缘几何稀/弱——实测 votes=1 柱高斯密度仅为
    # votes=4 的 37%）。margin 内容在最终场景 ply 裁剪丢弃。
    border_pad = int(aw.get("border_pad", 0))
    if border_pad:
        _stride_v = max(1, int(round(window_size * (1.0 - overlap_ratio))))
        if border_pad % _stride_v != 0:
            raise ValueError(
                f"border_pad={border_pad} 必须是窗 stride={_stride_v} 的整数倍"
            )
        if aw.get("active_windows"):
            raise ValueError("border_pad 暂不支持与 active_windows 同用")
        world = (world[0] + 2 * border_pad, world[1] + 2 * border_pad, world[2])
        windows = build_overlapping_windows(
            world, window_size=window_size, overlap_ratio=overlap_ratio
        )
        print(
            f"[anchorworld] border_pad={border_pad}：世界 {world}，"
            f"窗口 {len(windows)}（含 margin 环）"
        )

    # Optional whitelist of active lattice cells [grid_w, grid_h]; the rest of
    # the world stays empty (e.g. L-shaped two-edge runs). World size stays
    # W×H so coords of active windows are identical to a full-grid run.
    active_spec = aw.get("active_windows")
    if active_spec:
        active_set = {tuple(int(c) for c in pair) for pair in active_spec}
        windows = [
            w
            for w in windows
            if (int(w.grid_index[0]), int(w.grid_index[1])) in active_set
        ]
        if not windows:
            raise ValueError(f"active_windows={sorted(active_set)} matched no windows")
        print(
            f"[anchorworld] active_windows whitelist: {len(windows)}/{W * H} windows "
            f"{sorted(active_set)}"
        )

    cond_mode = _cond_mode(cfg)
    method_stamp["cond_mode"] = cond_mode
    method_stamp["cond_fusion"] = str(morph_cfg.get("cond_fusion", "blend")).lower()
    with open(os.path.join(out_dir, "debug", "method.json"), "w") as f:
        json.dump(method_stamp, f, indent=2)

    # Optional topology control: a world-covering semantic map, cropped per
    # window and encoded with the *same* CLIP vision tower, fused into the
    # text cross-attn context (concat/add). Training-free.
    topology_cfg = None
    topo_raw = cfg.get("topology") or aw.get("topology")
    if topo_raw:
        if not topo_raw.get("image"):
            raise ValueError("topology.image path is required when topology is configured")
        if cond_mode != "text":
            raise ValueError(
                "topology control currently requires cond_mode='text' (CLIP-vision 768-d "
                "tokens fused into the text cross-attn); got cond_mode=" + cond_mode
            )
        proj_root = os.path.abspath(os.path.join(config_dir, ".."))
        topology_cfg = {
            "image": _resolve_rel(topo_raw["image"], config_dir, proj_root),
            "fusion": str(topo_raw.get("fusion", "concat")).lower(),
            "weight": float(topo_raw.get("weight", 1.0)),
            "flip_y": bool(topo_raw.get("flip_y", False)),
        }
        if topology_cfg["fusion"] not in ("concat", "add"):
            raise ValueError(f"topology.fusion must be concat|add, got {topology_cfg['fusion']!r}")
        print(
            f"[anchorworld] topology control: map={topology_cfg['image']} "
            f"fusion={topology_cfg['fusion']} weight={topology_cfg['weight']}"
        )
    # Optional L1 TopoField: labeled filament map (roads/rivers/…) → a
    # world-space deterministic soft weight field + one text cond per class,
    # blended into sampling as continuous-element channels. Training-free.
    filaments_cfg = None
    fil_raw = cfg.get("filaments") or aw.get("filaments")
    if fil_raw:
        if not fil_raw.get("image"):
            raise ValueError("filaments.image path is required when filaments is configured")
        if not fil_raw.get("classes"):
            raise ValueError("filaments.classes (≥1 {name,color,prompt}) is required")
        if cond_mode != "text":
            raise ValueError("filaments currently requires cond_mode='text' (text cond per class)")
        proj_root = os.path.abspath(os.path.join(config_dir, ".."))
        filaments_cfg = {
            "image": _resolve_rel(fil_raw["image"], config_dir, proj_root),
            "flip_y": bool(fil_raw.get("flip_y", True)),
            "feather_frac": float(fil_raw.get("feather_frac", 0.012)),
            "color_tol": float(fil_raw.get("color_tol", 0.25)),
            "mode": str(fil_raw.get("mode", "mix")),
            "gain": float(fil_raw.get("gain", 2.0)),
            "posterior": fil_raw.get("posterior"),
            "half_width": float(fil_raw.get("half_width", 0.0)),
            "shoulder": float(fil_raw.get("shoulder", 2.0)),
            "width_from_ink": bool(fil_raw.get("width_from_ink", False)),
            "width_scale": float(fil_raw.get("width_scale", 1.0)),
            "min_half_width": float(fil_raw.get("min_half_width", 0.0)),
            "w_power": float(fil_raw.get("w_power", 1.0)),
            # geo_compose only: 复合算子参数（ground_pct/smooth_k/fill/…）
            "geo": fil_raw.get("geo"),
            # dual_blend only: SLAT-stage overrides (null → inherit top-level)
            "slat_sigma": fil_raw.get("slat_sigma"),
            "slat_cfg_interval": fil_raw.get("slat_cfg_interval"),
            "slat_cfg_strength": fil_raw.get("slat_cfg_strength"),
            "blend_attrs": list(fil_raw.get("blend_attrs", ["color"])),
            "w_max": float(fil_raw.get("w_max", 1.0)),
            "classes": [
                {**c, "image": _resolve_rel(c["image"], config_dir, proj_root)}
                if c.get("image") else c
                for c in fil_raw["classes"]
            ],
        }
        print(
            f"[anchorworld] filaments L1: map={filaments_cfg['image']} "
            f"classes={[c.get('name') for c in filaments_cfg['classes']]}"
        )

    if cond_mode == "text":
        anchor_entries = _resolve_text_anchors(cfg, out_dir)
    else:
        anchor_entries = _resolve_anchor_images(cfg, out_dir, config_dir, run_seed)
    anchor_positions = {a["id"]: tuple(a["position"]) for a in anchor_entries}
    anchor_ids, planar = anchors_to_planar_world(
        anchor_positions,
        window_size=window_size,
        overlap_ratio=overlap_ratio,
        voxel_to_world=voxel_to_world,
    )

    # Preview center weights for every window (sigma in same planar units as anchors)
    sigma_planar = sigma * voxel_to_world
    weights_preview = []
    for win in windows:
        cp = [
            win.center[0] * voxel_to_world,
            win.center[1] * voxel_to_world,
        ]
        w = anchor_gaussian_weights(cp, planar, sigma=sigma_planar)
        ai = anchor_index_for_window(win, anchor_ids, anchor_positions) if one_hot_at_anchors else None
        if ai is not None:
            w = np.zeros_like(w)
            w[ai] = 1.0
        entry = {
            "window": win.index,
            "grid_index": list(win.grid_index),
            "weights": {aid: float(ww) for aid, ww in zip(anchor_ids, w)},
        }
        if ai is not None:
            entry["one_hot_anchor"] = anchor_ids[ai]
        weights_preview.append(entry)
    _write_debug_plan(
        out_dir,
        world,
        windows,
        anchor_ids,
        planar,
        weights_preview,
        cond_fusion=str(morph_cfg.get("cond_fusion", "blend")).lower(),
        decode_mode=str(morph_cfg.get("decode_mode", "voronoi")).lower(),
    )
    print(f"[anchorworld] world={world} windows={len(windows)} anchors={anchor_ids}")
    print(
        f"[anchorworld] fusion={fusion_mode} cond={cond_mode} "
        f"cond_fusion={morph_cfg.get('cond_fusion', 'blend')} "
        f"decode={morph_cfg.get('decode_mode', 'voronoi')} "
        f"sigma={sigma} "
        f"weight_mode={weight_mode} overlap={overlap_ratio} "
        f"one_hot_at_anchors={one_hot_at_anchors} "
        f"cond_fusion={morph_cfg.get('cond_fusion', 'blend')}"
    )

    if dry_run:
        return _dry_run(cfg, out_dir, windows, overlap_ratio, tile_span, run_seed, view, t_start)

    if cond_mode == "text":
        from core.anchor_encoder import encode_text_anchors_to_cache
        from core.trellis_text import load_trellis_text_pipeline

        print("[anchorworld] loading TRELLIS text-to-3D pipeline ...")
        pipeline = load_trellis_text_pipeline()
        print(f"[anchorworld] encoding {len(anchor_entries)} text anchors (CLIP, no FLUX) ...")
        anchor_caches = encode_text_anchors_to_cache(
            pipeline=pipeline,
            anchor_configs=anchor_entries,
            cache_dir=os.path.join(out_dir, "cache"),
            seed=run_seed,
            run_solo=encode_solo,
            solo_sampler_params={
                "sparse_structure": {
                    "steps": morph_cfg.get("sparse_structure_steps", 25),
                    "cfg_strength": morph_cfg.get("cfg_strength", 3.5),
                },
                "slat": {
                    "steps": morph_cfg.get("slat_steps", 25),
                    "cfg_strength": morph_cfg.get("cfg_strength", 3.5),
                },
            },
        )
    else:
        from core.anchor_encoder import encode_anchors_to_cache
        from trellis.pipelines import TrellisImageTo3DPipeline  # type: ignore

        print("[anchorworld] loading TRELLIS image-to-3D pipeline ...")
        repo_arg = _env.resolve_trellis_repo()
        pipeline = TrellisImageTo3DPipeline.from_pretrained(repo_arg)
        pipeline.cuda()

        print(f"[anchorworld] encoding {len(anchor_entries)} image anchors ...")
        anchor_caches = encode_anchors_to_cache(
            pipeline=pipeline,
            anchor_configs=anchor_entries,
            cache_dir=os.path.join(out_dir, "cache"),
            seed=run_seed,
            run_solo=encode_solo,
            solo_sampler_params={
                "sparse_structure": {
                    "steps": morph_cfg.get("sparse_structure_steps", 25),
                    "cfg_strength": morph_cfg.get("cfg_strength", 3.5),
                },
                "slat": {
                    "steps": morph_cfg.get("slat_steps", 25),
                    "cfg_strength": morph_cfg.get("cfg_strength", 3.5),
                },
            },
        )

    if fusion_mode == "latent":
        from core.anchorworld.world_multidiffusion import run_strict_anchorworld

        scene_ply = run_strict_anchorworld(
            pipeline=pipeline,
            anchor_caches=anchor_caches,
            anchor_ids=anchor_ids,
            anchors_planar=planar,
            windows=windows,
            world_voxel=world,
            out_dir=out_dir,
            sigma=sigma_planar,
            morphing_params=morph_cfg,
            seed=run_seed,
            voxel_to_world=voxel_to_world,
            tile_span=tile_span,
            overlap_ratio=overlap_ratio,
            flip_y=bool(aw.get("flip_y", True)),
            prune_threshold=float(aw.get("prune_threshold", 1e-3)),
            anchor_grid_positions=anchor_positions,
            topology_cfg=topology_cfg,
            filaments_cfg=filaments_cfg,
            border_pad=border_pad,
        )
        print(f"[anchorworld] strict fused scene: {scene_ply}")
    else:
        per_window_log = []
        window_dirs = []
        for win in windows:
            tag = f"{win.grid_index[0]},{win.grid_index[1]}"
            win_dir = os.path.join(out_dir, f"win_{tag}")
            window_dirs.append(win_dir)
            t0 = time.perf_counter()
            print(f"[anchorworld] window {tag} (index={win.index}) ...")
            info = run_window_morphing(
                pipeline=pipeline,
                window=win,
                anchor_caches=anchor_caches,
                anchor_ids=anchor_ids,
                anchors_planar=planar,
                sigma=sigma_planar,
                morphing_params=morph_cfg,
                seed=run_seed + win.index * 17,
                save_path=win_dir,
                weight_mode=weight_mode,
                voxel_to_world=voxel_to_world,
                planar_axes=(0, 1),
                prune_threshold=float(aw.get("prune_threshold", 1e-3)),
            )
            elapsed = time.perf_counter() - t0
            per_window_log.append({"window": tag, "elapsed_s": elapsed, "meta": info["meta"]})
            print(f"[anchorworld] window {tag} done in {elapsed:.1f}s")
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        with open(os.path.join(out_dir, "debug", "per_window_log.json"), "w") as f:
            json.dump(per_window_log, f, indent=2)

        scene_ply = os.path.join(out_dir, "gaussians_scene.ply")
        fuse_overlapping_window_plys(
            window_dirs,
            windows,
            scene_ply,
            tile_span=tile_span,
            overlap_ratio=overlap_ratio,
            kernel_sigma_local=float(aw.get("kernel_sigma_local", 0.28)),
            flip_y=bool(aw.get("flip_y", True)),
        )
        print(f"[anchorworld] fused scene: {scene_ply}")

    splat_path = scene_ply.replace(".ply", ".splat")
    try:
        from core.slat_utils import ply_to_splat

        ply_to_splat(scene_ply, splat_path)
        print(f"[anchorworld] scene splat: {splat_path}")
    except Exception as e:
        print(f"[anchorworld] splat conversion failed: {e}")
        splat_path = None

    total = time.perf_counter() - t_start
    print(f"[anchorworld] total elapsed: {total:.1f}s")
    if view:
        _launch_viewer(splat_path or scene_ply, port=cfg.get("viewer", {}).get("port", 8000))
    return scene_ply


def _dry_run(cfg, out_dir, windows, overlap_ratio, tile_span, seed, view, t_start) -> str:
    """Synthesize placeholder PLYs and exercise overlap fusion."""
    import numpy as np
    from plyfile import PlyData, PlyElement

    rng = np.random.default_rng(seed)
    window_dirs = []
    for win in windows:
        tag = f"{win.grid_index[0]},{win.grid_index[1]}"
        win_dir = os.path.join(out_dir, f"win_{tag}")
        os.makedirs(win_dir, exist_ok=True)
        window_dirs.append(win_dir)
        n = 800
        dtype = [
            ("x", "f4"), ("y", "f4"), ("z", "f4"),
            ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
            ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
            ("opacity", "f4"),
            ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
            ("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4"),
        ]
        v = np.zeros(n, dtype=dtype)
        v["x"] = rng.uniform(-0.45, 0.45, n).astype(np.float32)
        v["y"] = rng.uniform(-0.2, 0.4, n).astype(np.float32)
        v["z"] = rng.uniform(-0.45, 0.45, n).astype(np.float32)
        v["opacity"] = np.full(n, 2.0, dtype=np.float32)
        v["scale_0"] = v["scale_1"] = v["scale_2"] = np.full(n, -5.0, dtype=np.float32)
        v["rot_0"] = np.ones(n, dtype=np.float32)
        # tint by window index
        v["f_dc_0"] = np.full(n, (win.grid_index[0] % 3) * 0.3, dtype=np.float32)
        v["f_dc_1"] = np.full(n, (win.grid_index[1] % 3) * 0.3, dtype=np.float32)
        v["f_dc_2"] = np.full(n, 0.2, dtype=np.float32)
        PlyData([PlyElement.describe(v, "vertex")]).write(os.path.join(win_dir, "mesh.ply"))
        with open(os.path.join(win_dir, "window_info.json"), "w") as f:
            json.dump({"dry_run": True, "grid_index": list(win.grid_index)}, f)

    from core.anchorworld.overlap_blend import fuse_overlapping_window_plys

    scene_ply = os.path.join(out_dir, "gaussians_scene.ply")
    fuse_overlapping_window_plys(
        window_dirs, windows, scene_ply,
        tile_span=tile_span, overlap_ratio=overlap_ratio,
    )
    print(f"[anchorworld:dry] scene: {scene_ply}")
    print(f"[anchorworld:dry] elapsed: {time.perf_counter() - t_start:.2f}s")
    if view:
        _launch_viewer(scene_ply)
    return scene_ply


def _launch_viewer(asset_path: str, port: int = 8000, auto_open: bool = False) -> None:
    root = Path(__file__).resolve().parent.parent
    serve = root / "viewer" / "serve.py"
    if not serve.exists():
        print("[anchorworld] viewer missing, skip")
        return
    asset = Path(asset_path).resolve()
    subprocess.Popen([
        sys.executable, str(serve),
        "--port", str(port),
        "--root", str(root),
        "--asset-root", str(asset.parent),
    ])
    time.sleep(1)
    print(f"[anchorworld] viewer: http://localhost:{port}/viewer/index.html?asset=/asset/{asset.name}")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
