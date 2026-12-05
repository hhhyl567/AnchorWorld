#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
from copy import deepcopy
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
SOURCE = Path("/root/gpufree-data/StyleMorphWorld")
SEEDS = (2025, 314, 42)

P = {
    "city": "A dense modern city downtown in bright daytime viewed from high above, dense clusters of tall gray and white skyscrapers and high-rise towers, glass and concrete city blocks and streets, bright clear daylight, wide aerial urban terrain map",
    "desert": "A perfectly flat and level sandy desert ground plane viewed straight down from above, smooth uniform rippled sand surface hugging the ground like a table, warm tan aerial terrain texture only, wide horizontal ground sheet, aerial satellite terrain map",
    "snow": "A perfectly flat white snow plain viewed straight down from above, smooth uniform snow surface hugging the ground like a table, a few small ice rocks only, cold white aerial terrain texture, wide horizontal ground sheet, aerial satellite terrain map",
    "forest": "A dense conifer forest landscape viewed straight down from above, tall evergreen pine and fir trees, dark green needle canopies, soft bright daylight, natural boreal woodland terrain, wide aerial terrain map",
    "town": "A small town downtown district in bright daytime viewed from high above, low and mid-rise shops and townhouses along streets, dense town blocks with roads and courtyards, bright clear daylight, wide aerial town terrain map",
    "farmland": "A perfectly flat patchwork of farmland fields viewed straight down from above, orderly crop parcels and dirt farm tracks hugging the ground like a table, warm earth and crop aerial terrain texture only, wide horizontal ground sheet, aerial satellite terrain map",
    "valley": "A perfectly flat and level green valley ground plane viewed straight down from above, flat grassy meadows with a winding blue river and scattered tiny low bushes, green aerial terrain texture, wide horizontal ground sheet, aerial satellite terrain map",
    "rock": "A rocky barren badlands landscape viewed straight down from above, exposed rock outcrops and dry stone ground, sparse scrub only, harsh bright daylight, arid rocky terrain, wide aerial terrain map",
    "village": "A daytime rural village viewed from high above, low-rise houses and cottages, dirt and paved village roads, small courtyards, gardens and farmland fields around the houses, bright clear daylight, wide aerial village terrain map",
    "oldtown": "An old town of stone buildings with red tile roofs viewed from high above, dense masonry blocks, narrow streets and small squares, bright clear daylight, wide aerial historic town terrain map",
    "jungle": "A dense tropical jungle viewed straight down from above, thick green canopy, broadleaf trees and undergrowth covering the ground, bright clear daylight, lush rainforest terrain, wide aerial terrain map",
    "industrial": "A gray industrial district viewed from high above, large factory halls, warehouses and paved roads, dense industrial blocks, bright clear daylight, wide aerial industrial terrain map",
    "salt": "A white dry salt flat viewed straight down from above, smooth pale salt crust hugging the ground like a table, sparse salt-crust texture only, bright clear daylight, wide horizontal ground sheet, aerial satellite terrain map",
    "fields": "Bright green terraced fields viewed straight down from above, stepped crop terraces connected to the ground, bright clear daylight, layered farmland terrain, wide aerial terrain map",
    "alpine": "A snow-covered rocky highland viewed straight down from above, white snow over exposed rock, moderate local relief, bright clear daylight, alpine terrain, wide aerial terrain map",
    "canyon": "A red sandstone canyon terrain viewed straight down from above, layered red rock walls and canyon floor connected to the ground, moderate local relief, bright clear daylight, wide aerial canyon terrain map",
    "ruins": "Pale stone ruins viewed from high above, broken walls, collapsed masonry and open stone plazas on the ground, bright clear daylight, wide aerial ruin terrain map",
    "dunes": "Orange sand dunes viewed straight down from above, warm orange dune ridges hugging the ground, bright clear daylight, arid dune terrain, wide aerial terrain map",
    "swamp": "A dark green swamp wetland viewed straight down from above, dense wetland vegetation and shallow water channels on the ground, no river network, bright clear daylight, wide aerial marsh terrain map",
    "ice": "A pale blue ice and snow plain viewed straight down from above, smooth icy ground sheet hugging the ground like a table, bright clear daylight, wide horizontal frozen terrain, aerial satellite terrain map",
}
THIN = {"desert", "snow", "farmland", "valley", "salt", "ice"}

CASE_SPECS = [
    ("case01_city_desert", 2, "mixed", [("city", (0, 0)), ("desert", (4, 4))]),
    ("case02_snow_forest", 2, "natural", [("snow", (0, 0)), ("forest", (4, 4))]),
    ("case03_town_farmland", 2, "urban", [("town", (0, 0)), ("farmland", (4, 4))]),
    ("case04_desert_valley", 2, "natural", [("desert", (0, 0)), ("valley", (4, 4))]),
    ("case05_rock_village", 2, "mixed", [("rock", (0, 0)), ("village", (4, 4))]),
    ("case06_oldtown_snow", 2, "mixed", [("oldtown", (0, 0)), ("snow", (4, 4))]),
    ("case07_city_snow_jungle", 3, "mixed", [("city", (0, 0)), ("snow", (4, 0)), ("jungle", (4, 4))]),
    ("case08_industrial_forest_salt", 3, "natural", [("industrial", (0, 0)), ("forest", (0, 4)), ("salt", (4, 4))]),
    ("case09_oldtown_fields_alpine", 3, "mixed", [("oldtown", (0, 0)), ("fields", (0, 4)), ("alpine", (4, 4))]),
    ("case10_city_snow_desert_jungle", 4, "mixed", [("city", (0, 0)), ("snow", (4, 0)), ("desert", (0, 4)), ("jungle", (4, 4))]),
    ("case11_industrial_canyon_forest_salt", 4, "natural", [("industrial", (0, 0)), ("canyon", (4, 0)), ("forest", (0, 4)), ("salt", (4, 4))]),
    ("case12_ruins_dunes_swamp_ice", 4, "mixed", [("ruins", (0, 0)), ("dunes", (4, 0)), ("swamp", (0, 4)), ("ice", (4, 4))]),
]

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
        "one_hot_at_anchors": False, "decode_mode": "logit_blend",
        "logit_blend_sigma": 16.0, "logit_blend_emit": "overlap",
        "overlap_opacity_mode": "coverage", "overlap_kernel_sigma": 0.1,
        "noise_screen": {"max_tries": 8, "max_thick_frac": 0.25, "screen_steps": 12, "thick_thresh": 24.0},
        "thin_ground": {"min_weight": 0.4, "max_span": 16, "keep_band": 10},
        "ground_align": {"percentile": 15, "smooth": 1, "interpolation": "bilinear"},
        "drop_underside": True, "ot_method": "hungarian",
        "ot_spatial": {"strength": 0.0, "max_iter": 50, "tol": 1e-6, "init": "linear"},
        "slat_coord_noise": True, "audit_stage_noise": True,
        "condition_norm_restore": False,
    },
    "viewer": {"port": 8000, "auto_open": False},
}

METHODS = {
    "bb": ("blend_center", "blend_center"),
    "linear_b": ("token_linear", "blend_center"),
    "ob": ("ot", "blend_center"),
    "bo": ("blend_center", "ot"),
    "oo": ("ot", "ot"),
}


def run_name(case: str, method: str, seed: int) -> str:
    return f"aw_exp_{case}_{method}_seed{seed}"


def make_config(case: str, anchors: list[dict], method: str, seed: int) -> dict:
    cfg = deepcopy(BASE)
    name = run_name(case, method, seed)
    cfg["name"] = name
    cfg["anchors"] = deepcopy(anchors)
    ss, slat = METHODS[method]
    cfg["morphing"].update({
        "seed": seed, "cond_fusion": ss,
        "ss_cond_fusion": ss, "slat_cond_fusion": slat,
    })
    cfg["morphing"]["thin_ground"]["anchor_ids"] = [a["id"] for a in anchors if a["id"] in THIN]
    if ss != "ot" and slat != "ot":
        cfg["morphing"].pop("ot_spatial", None)
    return cfg


def main() -> None:
    for sub in ("configs", "experiments", "logs", "paper", "scripts"):
        (EXP / sub).mkdir(parents=True, exist_ok=True)
    cases = {}
    rows = []
    gallery = {(case, 2025) for case, *_ in CASE_SPECS} | {(f"case{i:02d}_{name}", 314) for i, name in [
        (1, "city_desert"), (2, "snow_forest"), (3, "town_farmland"), (4, "desert_valley")
    ]}
    for case, count, environment, anchor_spec in CASE_SPECS:
        anchors = [{"id": aid, "position": list(pos), "label": aid, "prompt": P[aid]} for aid, pos in anchor_spec]
        cases[case] = {"case_id": case, "anchor_count": count, "environment": environment, "anchors": anchors}
        for seed in SEEDS:
            selection = "evaluation+gallery_predeclared" if (case, seed) in gallery else "evaluation"
            rows.append({
                "case_id": case, "anchor_count": count, "environment": environment,
                "seed": seed, "config": f"configs/aw_exp_{case}_<method>_seed{seed}.json",
                "selection": selection,
            })
            for method in ("bb", "linear_b", "ob"):
                cfg = make_config(case, anchors, method, seed)
                path = EXP / "configs" / f"{run_name(case, method, seed)}.json"
                path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
        for method in ("bo", "oo"):
            cfg = make_config(case, anchors, method, SEEDS[0])
            path = EXP / "configs" / f"{run_name(case, method, SEEDS[0])}.json"
            path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")

    with (EXP / "experiments/main_manifest.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    (EXP / "experiments/cases.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n")

    decoder = {
        "A": {"decode_mode": "tile"},
        "B": {"decode_mode": "overlap", "overlap_opacity_mode": "multiply"},
        "C": {"decode_mode": "overlap", "overlap_opacity_mode": "coverage"},
        "D": {"decode_mode": "logit_blend", "logit_blend_emit": "tile"},
        "E": {"decode_mode": "logit_blend", "logit_blend_emit": "overlap", "overlap_opacity_mode": "coverage"},
    }
    decoder_rows = []
    for case, *_ in CASE_SPECS:
        src = EXP / "configs" / f"{run_name(case, 'ob', SEEDS[0])}.json"
        for condition, overrides in decoder.items():
            cfg = json.loads(src.read_text())
            cfg["morphing"].update(overrides)
            name = f"aw_decoder_{case}_{condition}_seed{SEEDS[0]}"
            cfg["name"] = name
            (EXP / "configs" / f"{name}.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
            decoder_rows.append({"case_id": case, "seed": SEEDS[0], "condition": condition, "config": f"configs/{name}.json", "source_ob": run_name(case, "ob", SEEDS[0])})
    with (EXP / "experiments/decoder_manifest.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(decoder_rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(decoder_rows)

    code_files = [
        "core/anchorworld/overlap_blend.py", "core/anchorworld/decode_logit_blend.py",
        "core/anchorworld/world_multidiffusion.py", "core/anchorworld/stage_cond.py",
        "core/ot_cond_fusion.py", "core/spatial_ot_barycenter.py", "pipeline/build_anchorworld.py",
        "scripts/render_tile_previews.py",
    ]
    metadata = {
        "source": str(SOURCE), "python": "/opt/conda/envs/smw/bin/python",
        "git_commit": subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip(),
        "git_status": subprocess.check_output(["git", "-C", str(SOURCE), "status", "--short"], text=True),
        "code_sha256": {rel: hashlib.sha256((SOURCE / rel).read_bytes()).hexdigest() for rel in code_files},
        "platform": platform.platform(), "seeds": SEEDS,
        "main_runs": 108, "stage_additional_runs": 24, "decoder_conditions": 60,
    }
    metadata["gpu"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip()
    (EXP / "experiments/environment.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    freeze = subprocess.check_output([metadata["python"], "-m", "pip", "freeze"], text=True)
    (EXP / "experiments/pip_freeze.txt").write_text(freeze)
    print(f"Prepared {len(rows)} case-seed pairs, 108 main configs, 24 stage configs, 60 decoder configs")


if __name__ == "__main__":
    main()
