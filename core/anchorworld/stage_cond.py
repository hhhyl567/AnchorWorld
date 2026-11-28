"""Optional per-stage condition fusion and coordinate-keyed SLAT noise.

Absent keys keep the historical single ``cond_fusion`` path. Coordinate noise
is opt-in: the same world voxel gets the same initial vector regardless of
row order or which occupied subset a run keeps.
"""
from __future__ import annotations

import hashlib

import torch

_FUSIONS = ("blend", "blend_center", "ot", "token_linear")
_NORM_STAGES = ("ss", "slat", "both")


def resolve_stage_fusion(params: dict) -> dict:
    """Resolve SS/SLAT fusion and where radial norm restore applies.

    Legacy (no ``ss_cond_fusion`` / ``slat_cond_fusion`` /
    ``condition_norm_restore_stage``): both stages use ``cond_fusion``.
    Norm restore, if enabled, applies to that shared condition list.
    """
    if not isinstance(params, dict):
        raise ValueError("morphing params must be a dict")
    base = str(params.get("cond_fusion", "blend")).lower()
    has_ss = "ss_cond_fusion" in params and params.get("ss_cond_fusion") not in (None, "")
    has_slat = "slat_cond_fusion" in params and params.get("slat_cond_fusion") not in (None, "")
    ss = str(params["ss_cond_fusion"]).lower() if has_ss else base
    slat = str(params["slat_cond_fusion"]).lower() if has_slat else base
    if ss not in _FUSIONS or slat not in _FUSIONS:
        raise ValueError(f"unknown stage fusion ss={ss!r} slat={slat!r}")
    if base not in _FUSIONS:
        raise ValueError(f"unknown cond_fusion {base!r}")

    norm = bool(params.get("condition_norm_restore", False))
    has_stage = (
        "condition_norm_restore_stage" in params
        and params.get("condition_norm_restore_stage") not in (None, "")
    )
    if has_stage:
        norm_stage = str(params["condition_norm_restore_stage"]).lower()
        if norm_stage not in _NORM_STAGES:
            raise ValueError(
                f"condition_norm_restore_stage must be ss|slat|both, got {norm_stage!r}"
            )
        if not norm:
            raise ValueError(
                "condition_norm_restore_stage requires condition_norm_restore=true"
            )
    else:
        if norm and (has_ss or has_slat) and ss != slat:
            raise ValueError(
                "split ss/slat fusion with condition_norm_restore requires "
                "condition_norm_restore_stage (ss|slat|both)"
            )
        norm_stage = "both" if norm else "none"

    def _wants(which: str) -> bool:
        return bool(norm and norm_stage in (which, "both"))

    for which, fusion in (("ss", ss), ("slat", slat)):
        if _wants(which) and fusion not in ("ot", "token_linear"):
            raise ValueError(
                f"condition_norm_restore on {which} requires ot or token_linear, got {fusion}"
            )

    legacy = not has_ss and not has_slat and not has_stage
    return {
        "ss": ss,
        "slat": slat,
        "norm_stage": norm_stage,
        "norm_ss": _wants("ss"),
        "norm_slat": _wants("slat"),
        "legacy": legacy,
        "split": ss != slat,
    }


def coord_indexed_noise(
    coords: torch.Tensor,
    channels: int,
    world_voxel: tuple[int, int, int] | list[int],
    seed: int,
    *,
    device,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, str]:
    """Dense world noise gathered by voxel coordinate, not by row index.

    ``world_voxel`` is the planned spatial size ``(X, Y, Z)``. ``coords`` are
    ``[N, 4]`` as ``(batch, x, y, z)``. The field shape uses that world size
    and ``max(batch)+1``; occupied subsets and row order do not change the
    vector stored at a given coordinate. Coordinates outside the world raise.
    """
    if int(channels) < 1:
        raise ValueError("channels must be positive")
    index = coords.detach().to(device=device).long()
    if index.ndim != 2 or index.shape[1] < 4:
        raise ValueError(f"coords shape {tuple(coords.shape)} expected [N,4]")
    x_size, y_size, z_size = (int(world_voxel[0]), int(world_voxel[1]), int(world_voxel[2]))
    if min(x_size, y_size, z_size) < 1:
        raise ValueError(f"invalid world_voxel {world_voxel}")
    batch, xs, ys, zs = index[:, 0], index[:, 1], index[:, 2], index[:, 3]
    if index.shape[0] == 0:
        raise ValueError("coords is empty")
    if int(batch.min()) < 0 or int(xs.min()) < 0 or int(ys.min()) < 0 or int(zs.min()) < 0:
        raise ValueError("negative voxel coordinate")
    if int(xs.max()) >= x_size or int(ys.max()) >= y_size or int(zs.max()) >= z_size:
        raise ValueError(
            f"coord max {(int(xs.max()), int(ys.max()), int(zs.max()))} "
            f"outside world_voxel {(x_size, y_size, z_size)}"
        )
    n_batch = int(batch.max()) + 1
    torch.manual_seed(int(seed))
    field = torch.randn(n_batch, int(channels), x_size, y_size, z_size, device=device, dtype=dtype)
    feats = field[batch, :, xs, ys, zs].contiguous()
    digest = hashlib.sha256(field.detach().float().cpu().numpy().tobytes()).hexdigest()
    return feats, digest
