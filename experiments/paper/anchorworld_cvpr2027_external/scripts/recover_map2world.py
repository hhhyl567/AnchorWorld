#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

EXP = Path(__file__).resolve().parents[1]
REPO = Path("/root/gpufree-data/3DGS/Map2World/upstream/Map2World")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(EXP / "scripts"))

from recovery_common import corrected_summary, finish_run, prepare_run
from convert_zup_to_yup import sha256
from trellis import models
from trellis.modules.sparse import SparseTensor
from trellis.pipelines import TrellisTextTo3DPipeline


def remove_volume_outliers(gaussian, sigma=3.0):
    volume = gaussian.get_scaling.prod(dim=1)
    threshold = volume.mean() + sigma * volume.std(unbiased=False)
    keep = volume <= threshold
    gaussian._xyz = gaussian._xyz[keep]
    gaussian._features_dc = gaussian._features_dc[keep]
    gaussian._features_rest = gaussian._features_rest[keep] if gaussian._features_rest is not None else None
    gaussian._scaling = gaussian._scaling[keep]
    gaussian._rotation = gaussian._rotation[keep]
    gaussian._opacity = gaussian._opacity[keep]
    return gaussian


@torch.inference_mode()
def decode(decoder, run: Path) -> float:
    start = time.perf_counter()
    bundles = sorted(run.glob("logs/*/stage1_ss_slat.pt"))
    if len(bundles) != 1:
        raise RuntimeError(f"Expected one retained stage1 latent bundle in {run}, got {len(bundles)}")
    bundle = torch.load(bundles[0], map_location="cpu", weights_only=True)
    size = torch.tensor((3, 3, 1))
    slat = SparseTensor(
        feats=bundle["slat"]["feats"].cuda(), coords=bundle["slat"]["coords"].cuda()
    )
    decoder.change_resolution(size)
    gaussian = decoder(slat, None, float(size.max()))[0]
    gaussian = TrellisTextTo3DPipeline._normalize_gaussian_for_mapsize(None, gaussian, size)
    gaussian = remove_volume_outliers(gaussian)
    gaussian.save_ply(str(run / "scene_native.ply"), transform=None)
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    config = json.loads((EXP / "experiments/map2world_runtime_pipeline.json").read_text())
    decoder = models.from_pretrained(config["args"]["models"]["slat_decoder_gs"]).cuda().eval()
    for run in sorted(EXP.glob("outputs/ext_map2world_stage1_*")):
        if args.only and run.name != args.only:
            continue
        if corrected_summary(run) is not None:
            continue
        expected_hash = prepare_run(run)
        decode_s = decode(decoder, run)
        actual_hash = sha256(run / "scene_native.ply")
        summary = finish_run(run, 3, decode_s, actual_hash == expected_hash)
        print(f"[map2world recovered] {run.name}: AC={summary['AC']:.6f} RS={summary['RS']:.6f} "
              f"failure={summary['failure']} hash_match={actual_hash == expected_hash}", flush=True)


if __name__ == "__main__":
    main()
