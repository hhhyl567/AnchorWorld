#!/usr/bin/env python3
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO = Path("/root/gpufree-data/3DGS/Map2World/upstream/Map2World")
LOCAL_MODEL = Path("/root/gpufree-data/models/TRELLIS-text-xlarge")
LOCAL_IMAGE = Path("/root/gpufree-data/models/TRELLIS-image-large")
LOCAL_CLIP = Path("/root/gpufree-data/models/clip-vit-large-patch14")
EXP = Path(__file__).resolve().parents[1]
RESOLVED_CONFIG = EXP / "experiments/map2world_runtime_pipeline.json"


def resolve_pipeline() -> None:
    config = json.loads((LOCAL_MODEL / "pipeline.json").read_text())
    models = config["args"]["models"]
    for key, value in list(models.items()):
        if value.startswith("ckpts/"):
            models[key] = str(LOCAL_MODEL / value)
        elif value.startswith("JeffreyXiang/TRELLIS-image-large/ckpts/"):
            models[key] = str(LOCAL_IMAGE / "ckpts" / value.rsplit("/", 1)[-1])
    config["args"]["text_cond_model"] = str(LOCAL_CLIP)
    RESOLVED_CONFIG.write_text(json.dumps(config, indent=2) + "\n")


resolve_pipeline()
sys.path.insert(0, str(REPO))

from trellis.pipelines import TrellisTextTo3DPipeline
from trellis.representations.gaussian.gaussian_model import Gaussian
import utils

original_from_pretrained = TrellisTextTo3DPipeline.from_pretrained
original_save_ply = Gaussian.save_ply
original_save_spark_assets = utils.save_spark_gaussian_assets


def local_from_pretrained(path, *args, **kwargs):
    if path == "microsoft/TRELLIS-text-xlarge":
        if not (LOCAL_MODEL / "pipeline.json").is_file():
            raise FileNotFoundError(f"Map2World XL model is not ready: {LOCAL_MODEL}")
        path = str(RESOLVED_CONFIG)
    return original_from_pretrained(path, *args, **kwargs)


def retaining_save_ply(self, path, *args, **kwargs):
    result = original_save_ply(self, path, *args, **kwargs)
    source = Path(path)
    retained = source.with_suffix(".retained.ply")
    shutil.copy2(source, retained)
    print(f"[external-wrapper] retained Gaussian PLY: {retained}")
    return result


def absolute_save_spark_assets(gaussian, outdir):
    return original_save_spark_assets(gaussian, str(Path(outdir).resolve()))


TrellisTextTo3DPipeline.from_pretrained = staticmethod(local_from_pretrained)
Gaussian.save_ply = retaining_save_ply
utils.save_spark_gaussian_assets = absolute_save_spark_assets

import runpy

runpy.run_path(str(REPO / "stage1_SceneGeneration.py"), run_name="__main__")
