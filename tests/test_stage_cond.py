"""Stage fusion defaults and coordinate-keyed SLAT noise."""
import torch

from core.anchorworld.stage_cond import coord_indexed_noise, resolve_stage_fusion


def test_legacy_single_fusion_unchanged():
    plan = resolve_stage_fusion({"cond_fusion": "ot"})
    assert plan["legacy"] is True
    assert plan["ss"] == "ot" and plan["slat"] == "ot"
    assert plan["norm_stage"] == "none" and plan["split"] is False

    plan = resolve_stage_fusion({"cond_fusion": "ot", "condition_norm_restore": True})
    assert plan["legacy"] is True
    assert plan["norm_stage"] == "both"
    assert plan["norm_ss"] and plan["norm_slat"]


def test_split_norm_only_on_ss():
    plan = resolve_stage_fusion({
        "cond_fusion": "ot",
        "ss_cond_fusion": "ot",
        "slat_cond_fusion": "blend_center",
        "condition_norm_restore": True,
        "condition_norm_restore_stage": "ss",
    })
    assert plan["legacy"] is False
    assert plan["split"] is True
    assert plan["norm_ss"] is True
    assert plan["norm_slat"] is False
    assert plan["slat"] == "blend_center"


def test_split_norm_without_stage_raises():
    try:
        resolve_stage_fusion({
            "ss_cond_fusion": "ot",
            "slat_cond_fusion": "blend_center",
            "condition_norm_restore": True,
        })
    except ValueError as e:
        assert "condition_norm_restore_stage" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_norm_on_blend_stage_raises():
    try:
        resolve_stage_fusion({
            "ss_cond_fusion": "blend_center",
            "slat_cond_fusion": "blend_center",
            "condition_norm_restore": True,
            "condition_norm_restore_stage": "ss",
        })
    except ValueError as e:
        assert "blend_center" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_coord_noise_ignores_row_order_and_subset():
    world = (6, 5, 4)
    full = torch.tensor([
        [0, 1, 2, 3],
        [0, 4, 0, 1],
        [0, 0, 4, 2],
        [0, 5, 3, 0],
    ], dtype=torch.int32)
    feats, digest = coord_indexed_noise(full, 3, world, seed=2026, device="cpu")
    shuffled = full[torch.tensor([2, 0, 3, 1])]
    feats_s, digest_s = coord_indexed_noise(shuffled, 3, world, seed=2026, device="cpu")
    assert digest == digest_s
    order = [2, 0, 3, 1]
    assert torch.equal(feats_s, feats[order])

    subset = full[:2]
    other = torch.tensor([[0, 5, 3, 0], [0, 1, 2, 3], [0, 2, 2, 1]], dtype=torch.int32)
    a, da = coord_indexed_noise(subset, 3, world, seed=2026, device="cpu")
    b, db = coord_indexed_noise(other, 3, world, seed=2026, device="cpu")
    assert da == db == digest
    assert torch.equal(a[0], b[1])
    assert not torch.equal(a[0], b[2])


def test_coord_noise_rejects_outside_world():
    coords = torch.tensor([[0, 6, 0, 0]], dtype=torch.int32)
    try:
        coord_indexed_noise(coords, 2, (6, 4, 4), seed=1, device="cpu")
    except ValueError as e:
        assert "outside" in str(e)
    else:
        raise AssertionError("expected ValueError")
