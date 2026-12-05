#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import torch

EXP = Path(__file__).resolve().parents[1]
TW = Path("/root/gpufree-data/3DGS/TRELLISWORLD")
sys.path.insert(0, str(TW))
sys.path.insert(0, str(EXP / "scripts"))

from recovery_common import corrected_summary, finish_run, prepare_run
from trellisworld.backend import TrellisBackend
from trellisworld.render import save_gaussian_ply
from trellisworld.tiling import sparse_memberships, tiles_for


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.inference_mode()
def decode(backend: TrellisBackend, decoder, run: Path) -> float:
    start = time.perf_counter()
    data = torch.load(run / "slat.pt", map_location="cpu", weights_only=True)
    device = backend.device
    coords = data["coords"].to(device)
    norm = backend.pipeline["slat_normalization"]
    feats = data["normalized_feats"].to(device)
    feats = feats * torch.tensor(norm["std"], device=device)[None] + torch.tensor(norm["mean"], device=device)[None]
    chunks = data["config"]["chunks"]
    shape_slat = tuple(c * 64 for c in chunks)
    gs_tiles = tiles_for(shape_slat, 64, 64)
    memberships = sparse_memberships(coords, gs_tiles, torch.ones((64,) * 3, device=device))
    chunk_center_shift = (torch.tensor(chunks, device=device) - 1) / 2
    parts = []
    for tile, (idx, local, _) in zip(gs_tiles, memberships):
        if not len(idx):
            continue
        gaussian = decoder(backend.sparse(feats[idx], local))[0]
        shift = torch.tensor(tile.origin, device=device) / 64 - chunk_center_shift
        gaussian.from_xyz(gaussian.get_xyz + shift)
        parts.append(dict(xyz=gaussian.get_xyz.cpu(), scaling=gaussian.get_scaling.cpu(),
                          rotation=gaussian.get_rotation.cpu(), opacity=gaussian.get_opacity.cpu(),
                          features=gaussian.get_features.cpu()))
    scene = {key: torch.cat([part[key] for part in parts])
             for key in ("xyz", "scaling", "rotation", "opacity", "features")}
    save_gaussian_ply(scene, run / "scene_native.ply")
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    backend = TrellisBackend()
    decoder = backend.activate("gs_decoder")
    for run in sorted(EXP.glob("outputs/ext_trellisworld_reproduction_*")):
        if args.only and run.name != args.only:
            continue
        if corrected_summary(run) is not None:
            continue
        expected_hash = prepare_run(run)
        decode_s = decode(backend, decoder, run)
        actual_hash = sha256(run / "scene_native.ply")
        summary = finish_run(run, 1, decode_s, actual_hash == expected_hash)
        print(f"[trellisworld recovered] {run.name}: AC={summary['AC']:.6f} RS={summary['RS']:.6f} "
              f"failure={summary['failure']} hash_match={actual_hash == expected_hash}", flush=True)


if __name__ == "__main__":
    main()
