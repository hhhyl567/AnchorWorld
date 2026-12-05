#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

EXP = Path(__file__).resolve().parents[1]
SOURCE = Path("/root/gpufree-data/StyleMorphWorld")
PY = "/opt/conda/envs/smw/bin/python"
SEEDS = (1201, 2302, 3403)
P = {
    "city": "A dense modern city downtown in bright daytime viewed from high above, dense clusters of tall gray and white skyscrapers and high-rise towers, glass and concrete city blocks and streets, bright clear daylight, wide aerial urban terrain map",
    "forest": "A dense conifer forest landscape viewed straight down from above, tall evergreen pine and fir trees, dark green needle canopies, soft bright daylight, natural boreal woodland terrain, wide aerial terrain map",
    "fields": "Bright green terraced fields viewed straight down from above, stepped crop terraces connected to the ground, bright clear daylight, layered farmland terrain, wide aerial terrain map",
    "industrial": "A gray industrial district viewed from high above, large factory halls, warehouses and paved roads, dense industrial blocks, bright clear daylight, wide aerial industrial terrain map",
}
CONCEPTS = {
    "road": "A long continuous flat dirt road seen from directly overhead, smooth packed earth surface, light brown tan dirt track, a single connected road with gentle curves, aerial top-down view on flat ground",
    "river": "A long continuous smooth river seen from directly overhead, calm clear river water, a single connected continuous channel with gentle curves, aerial top-down view on flat ground",
    "wall": "A long continuous ancient city defensive wall seen from directly overhead, tall weathered gray stone and brick wall with crenellated battlements, a single connected fortified wall with occasional guard towers, aerial top-down view on flat ground",
}
BASE = {
    "grid": {"w": 5, "h": 5},
    "anchorworld": {
        "cond_mode": "text", "fusion_mode": "latent", "window_size": 64,
        "overlap_ratio": 0.5, "sigma": 80.0, "weight_mode": "spatial",
        "tile_span": 1.0, "prune_threshold": 0.0001, "flip_y": True,
    },
    "morphing": {
        "sparse_structure_steps": 25, "slat_steps": 25, "cfg_strength": 7.5,
        "cfg_interval": [0.5, 1.0], "rescale_t": 3.0,
        "one_hot_at_anchors": False, "cond_fusion": "ot",
        "ss_cond_fusion": "ot", "slat_cond_fusion": "blend_center",
        "decode_mode": "logit_blend", "logit_blend_sigma": 16.0,
        "logit_blend_emit": "overlap", "overlap_opacity_mode": "coverage",
        "overlap_kernel_sigma": 0.1,
        "noise_screen": {"max_tries": 8, "max_thick_frac": 0.25, "screen_steps": 12, "thick_thresh": 24.0},
        "thin_ground": {"min_weight": 0.4, "max_span": 16, "keep_band": 10, "anchor_ids": []},
        "ground_align": {"percentile": 15, "smooth": 1, "interpolation": "bilinear"},
        "drop_underside": True, "ot_method": "hungarian",
        "ot_spatial": {"strength": 0.0, "max_iter": 50, "tol": 1e-6, "init": "linear"},
        "slat_coord_noise": True, "audit_stage_noise": True,
        "condition_norm_restore": False,
    },
    "viewer": {"port": 8000, "auto_open": False},
}


def anchors_for(grid: int, kinds: tuple[str, ...]) -> list[dict]:
    positions = {
        2: ((0, 0), (grid - 1, grid - 1)),
        3: ((0, 0), (grid - 1, 0), (0, grid - 1)),
        4: ((0, 0), (grid - 1, 0), (0, grid - 1), (grid - 1, grid - 1)),
    }
    return [
        {"id": kind, "position": list(pos), "label": kind, "prompt": P[kind]}
        for kind, pos in zip(kinds, positions[len(kinds)])
    ]


def write_config(name: str, group: str, cfg: dict) -> None:
    cfg["name"] = name
    cfg["experiment"]["run"] = name
    cfg["experiment"]["group"] = group
    (EXP / "configs" / f"{name}.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")


def topo_config(concept: str, condition: str, seed: int, layout: str, image: Path) -> dict:
    cfg = deepcopy(BASE)
    cfg["anchors"] = anchors_for(5, ("city", "forest", "fields", "industrial"))
    cfg["anchorworld"]["border_pad"] = 32
    cfg["morphing"]["seed"] = seed
    prompt = CONCEPTS[concept]
    if layout == "height_relief":
        prompt = "A long continuous ancient defensive wall seen from directly overhead, alternating tall guard towers and lower stone curtain wall segments, substantial height variation along one connected fortified wall, weathered gray stone, aerial top-down view"
    cfg["filaments"] = {
        "image": str(image), "flip_y": True, "mode": "geo_compose",
        "half_width": 3.5, "shoulder": 2.0, "w_power": 1.0,
        "slat_sigma": 80, "slat_cfg_interval": [0.5, 1.0],
        "geo": {
            "ground_pct": 15.0, "smooth_k": 5, "fill": True, "fill_down": True,
            "compose_donors": {"repaint": {"thick": 8}},
            "appearance_blend": "oneway", "surface_channel": True,
            "slope_cut": False, "slope_lambda": 1.0,
            "slat_provenance": {"enabled": True, "dilate": 2, "dilate_weight": 0.5},
            "bank_h": 0.0, "slat_cond": "global", "env_bleed": None,
            "seam_cut": True,
        },
        "classes": [{"name": concept, "color": "black", "prompt": prompt}],
        "width_from_ink": True, "min_half_width": 2.5,
    }
    if condition == "no_geo":
        cfg["filaments"]["mode"] = "mix"
        cfg["filaments"].pop("geo")
    elif condition == "no_provenance":
        cfg["filaments"]["geo"]["slat_provenance"]["enabled"] = False
    elif condition == "no_feature_protection":
        cfg["filaments"]["geo"].pop("appearance_blend")
    cfg["experiment"] = {
        "concept": concept, "condition": condition, "layout": layout,
        "seed": seed, "method": "OB", "postprocessing": "disabled",
    }
    return cfg


def make_parallel_map(path: Path) -> None:
    image = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(image)
    for x in (190, 322):
        points = [(x + int(12 * np.sin(y / 90.0)), y) for y in range(35, 478, 3)]
        draw.line(points, fill="black", width=10)
    image.save(path)


def prepare_topo() -> list[dict]:
    maps = EXP / "assets/topology_maps"
    maps.mkdir(parents=True, exist_ok=True)
    parallel = maps / "parallel_paths.png"
    make_parallel_map(parallel)
    source_maps = {
        "branch_cross": SOURCE / "assets/topology_maps/serpentine_cross_v1.png",
        "loop": SOURCE / "assets/topology_maps/meander_loop_v1.png",
        "parallel": parallel,
        "width": SOURCE / "assets/topology_maps/meander_widthgrad_v1.png",
        "height_relief": SOURCE / "assets/topology_maps/scurve_diag_v1.png",
    }
    rows = []
    for concept in CONCEPTS:
        for seed in SEEDS:
            for condition in ("full", "no_geo", "no_provenance", "no_feature_protection"):
                name = f"topo_component_{concept}_{condition}_seed{seed}"
                cfg = topo_config(concept, condition, seed, "branch_cross", source_maps["branch_cross"])
                if condition in ("no_provenance", "no_feature_protection"):
                    source = f"topo_component_{concept}_full_seed{seed}"
                    cfg["experiment"]["cache_source"] = source
                    cfg["filaments"]["geo"]["env_coords_cache"] = str(EXP / "outputs/topo" / source / "cache/world_coords_env.pt")
                elif condition == "full":
                    cfg["filaments"]["geo"]["env_coords_cache"] = str(EXP / "assets/env_cache" / f"world_coords_seed{seed}.pt")
                    if concept == "road":
                        cfg["experiment"]["cache_source"] = str(
                            EXP / "failed_runs" / f"{name}_unmatched_environment_margin" / "cache"
                        )
                write_config(name, "topo", cfg)
                rows.append({"run": name, "group": "topo", "study": "component", "concept": concept,
                             "condition": condition, "layout": "branch_cross", "seed": seed,
                             "grid": 5, "J": 25, "K": 4, "config": f"configs/{name}.json"})
    for concept in CONCEPTS:
        for layout in ("loop", "parallel", "width"):
            if concept == "wall" and layout == "loop":
                layouts = (layout, "height_relief")
            else:
                layouts = (layout,)
            for actual_layout in layouts:
                seed = SEEDS[0]
                name = f"topo_layout_{actual_layout}_{concept}_full_seed{seed}"
                cfg = topo_config(concept, "full", seed, actual_layout, source_maps[actual_layout])
                cfg["filaments"]["geo"]["env_coords_cache"] = str(EXP / "assets/env_cache" / f"world_coords_seed{seed}.pt")
                write_config(name, "topo", cfg)
                rows.append({"run": name, "group": "topo", "study": "layout", "concept": concept,
                             "condition": "full", "layout": actual_layout, "seed": seed,
                             "grid": 5, "J": 25, "K": 4, "config": f"configs/{name}.json"})
    return rows


def prepare_scale() -> list[dict]:
    rows = []
    seen = {}
    specifications = []
    for kinds in (("city", "forest"), ("city", "forest", "fields"), ("city", "forest", "fields", "industrial")):
        specifications.append(("fixed_J", 3, kinds))
    for grid in (2, 3, 4, 5):
        specifications.append(("fixed_K", grid, ("city", "forest", "fields", "industrial")))
    for scan, grid, kinds in specifications:
        for seed in SEEDS:
            name = f"scale_grid{grid}_K{len(kinds)}_ob_seed{seed}"
            if name in seen:
                cfg = seen[name]
                cfg["experiment"]["scans"] = sorted(set(cfg["experiment"]["scans"] + [scan]))
                write_config(name, "scale", cfg)
            else:
                cfg = deepcopy(BASE)
                cfg["grid"] = {"w": grid, "h": grid}
                cfg["anchorworld"]["sigma"] = 40.0
                cfg["morphing"]["seed"] = seed
                cfg["anchors"] = anchors_for(grid, kinds)
                cfg["experiment"] = {"scans": [scan], "seed": seed, "method": "OB",
                                     "condition": "full", "concept": "none", "layout": "corners"}
                write_config(name, "scale", cfg)
                seen[name] = cfg
            rows.append({"run": name, "group": "scale", "study": scan, "concept": "none",
                         "condition": "full", "layout": "corners", "seed": seed,
                         "grid": grid, "J": grid * grid, "K": len(kinds), "config": f"configs/{name}.json"})
    return rows


def main() -> None:
    for sub in ("configs", "experiments", "logs", "metrics", "paper", "outputs/topo", "outputs/scale"):
        (EXP / sub).mkdir(parents=True, exist_ok=True)
    topo = prepare_topo()
    scale = prepare_scale()
    for name, rows in (("topo_manifest.tsv", topo), ("scale_manifest.tsv", scale)):
        with (EXP / "experiments" / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
    code_files = [
        "core/anchorworld/world_multidiffusion.py", "core/anchorworld/stage_cond.py",
        "core/ot_cond_fusion.py", "core/spatial_ot_barycenter.py", "core/topo_compose.py",
        "core/topo_assemble.py", "core/topo_field.py", "core/topo_persistence.py",
        "pipeline/build_anchorworld.py", "scripts/render_tile_previews.py",
        "scripts/topo_continuity.py",
    ]
    metadata = {
        "source": str(SOURCE), "python": PY,
        "git_commit": subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip(),
        "git_status": subprocess.check_output(["git", "-C", str(SOURCE), "status", "--short"], text=True),
        "code_sha256": {rel: hashlib.sha256((SOURCE / rel).read_bytes()).hexdigest() for rel in code_files},
        "platform": platform.platform(), "seeds": SEEDS,
        "anchor_semantics": list(P), "excluded_anchor_semantics": ["snow", "desert", "dunes", "sand_flat"],
        "topo_runs": len(topo), "scale_manifest_rows": len(scale),
        "scale_unique_runs": len({r["run"] for r in scale}),
        "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip(),
    }
    (EXP / "experiments/environment.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    freeze = subprocess.check_output([PY, "-m", "pip", "freeze"], text=True)
    (EXP / "experiments/pip_freeze.txt").write_text(freeze)
    print(f"Prepared {len(topo)} topo runs and {len(scale)} scale rows ({metadata['scale_unique_runs']} unique scale runs)")


if __name__ == "__main__":
    main()
