"""image_mode：参考图 cond 的注入形态（core/topo_field.py）。

用假 CLIP 视觉塔/假 pipeline 隔离模型加载，只测 token 变换与拼接逻辑。
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from core import topo_field
from core.topo_field import build_class_cond_dict, encode_image_cond


class _FakeBatch(dict):
    def to(self, device):
        return self


class _FakeProc:
    def __call__(self, img, return_tensors="pt"):
        return _FakeBatch()


class _FakeOut:
    def __init__(self, hs):
        self.last_hidden_state = hs


class _FakeClip:
    def __init__(self, hs):
        self._hs = hs

    def vision_model(self, **kw):
        return _FakeOut(self._hs)

    def visual_projection(self, x):
        return x


class _FakePipeline:
    """get_cond 返回可区分形状/统计的文本 cond。"""

    def get_cond(self, prompts):
        prompt = prompts[0]
        if prompt == "":
            cond = torch.full((1, 77, 768), -0.1) + torch.randn(1, 77, 768) * 1.3
        else:
            cond = torch.randn(1, 77, 768)
        return {"cond": cond, "neg_cond": torch.zeros(1, 77, 768)}


@pytest.fixture()
def fake_clip(monkeypatch, tmp_path):
    hs = torch.randn(1, 257, 768) * 0.36  # 模拟视觉塔小范数 token
    monkeypatch.setitem(topo_field._CLIP_VISION_CACHE, "processor", _FakeProc())
    monkeypatch.setitem(topo_field._CLIP_VISION_CACHE, "model", _FakeClip(hs))
    img = np.full((8, 8, 3), 127, dtype=np.uint8)
    p = tmp_path / "ref.png"
    Image.fromarray(img).save(p)
    return str(p), hs


def test_patch_mode_passthrough(fake_clip):
    path, hs = fake_clip
    out = encode_image_cond(path, device="cpu", mode="patch")
    assert out.shape == (1, 257, 768)
    assert torch.allclose(out, hs)


def test_cls_mode_single_token(fake_clip):
    path, hs = fake_clip
    out = encode_image_cond(path, device="cpu", mode="cls")
    assert out.shape == (1, 1, 768)
    assert torch.allclose(out, hs[:, :1])


def test_norm_mode_aligns_stats(fake_clip):
    path, _ = fake_clip
    ref = torch.full((1, 77, 768), -0.11) + torch.randn(1, 77, 768) * 1.3
    out = encode_image_cond(path, device="cpu", mode="norm", ref=ref)
    assert out.shape == (1, 257, 768)
    assert abs(out.mean().item() - ref.mean().item()) < 1e-4
    assert abs(out.std().item() - ref.std().item()) < 1e-2


def test_norm_mode_requires_ref(fake_clip):
    path, _ = fake_clip
    with pytest.raises(ValueError):
        encode_image_cond(path, device="cpu", mode="norm")


def test_unknown_mode_raises(fake_clip):
    path, _ = fake_clip
    with pytest.raises(ValueError):
        encode_image_cond(path, device="cpu", mode="bogus")


def test_mix_mode_concats_text_and_image(fake_clip):
    path, _ = fake_clip
    cls = {"name": "x", "image": path, "prompt": "some prompt", "image_mode": "mix"}
    out = build_class_cond_dict(_FakePipeline(), cls, device="cpu")
    assert out["cond"].shape == (1, 77 + 257, 768)
    assert out["neg_cond"].shape == (1, 77, 768)


def test_mix_mode_requires_prompt(fake_clip):
    path, _ = fake_clip
    cls = {"name": "x", "image": path, "image_mode": "mix"}
    with pytest.raises(ValueError):
        build_class_cond_dict(_FakePipeline(), cls, device="cpu")


def test_default_mode_is_patch(fake_clip):
    path, hs = fake_clip
    cls = {"name": "x", "image": path}
    out = build_class_cond_dict(_FakePipeline(), cls, device="cpu")
    assert out["cond"].shape == (1, 257, 768)


def test_none_image_mode_falls_back_to_patch(fake_clip):
    # parse_filament_map 对未给 image_mode 的类写入显式 None，不得变成 "None" 模式。
    path, hs = fake_clip
    cls = {"name": "x", "image": path, "image_mode": None}
    out = build_class_cond_dict(_FakePipeline(), cls, device="cpu")
    assert out["cond"].shape == (1, 257, 768)


def test_parse_filament_map_passes_image_mode(tmp_path):
    import numpy as np
    from core.topo_field import parse_filament_map

    img = np.zeros((16, 16, 3), dtype=np.uint8)
    img[4:12, 4:12] = 255  # 白底黑点块
    img[6:10, 6:10] = 0
    p = tmp_path / "m.png"
    Image.fromarray(img).save(p)
    parsed = parse_filament_map(
        str(p),
        [{"name": "r", "color": "black", "image": "ref.png",
          "image_mode": "mix", "image_stage": "slat"}],
    )
    assert parsed["classes"][0]["image_mode"] == "mix"
    assert parsed["classes"][0]["image"] == "ref.png"
    assert parsed["classes"][0]["image_stage"] == "slat"


def test_image_stage_slat_decouples(fake_clip):
    """slat 档：SS 侧（class_cond_dict）用文本，SLAT 侧（filament_conds）用图像。"""
    from core.topo_field import build_filament_conds

    path, _ = fake_clip
    cls = {"name": "x", "image": path, "prompt": "p", "image_stage": "slat"}
    ss = build_class_cond_dict(_FakePipeline(), cls, device="cpu")
    assert ss["cond"].shape == (1, 77, 768)  # 文本 token
    slat = build_filament_conds(_FakePipeline(), {"classes": [cls]}, device="cpu")
    assert slat[0].shape == (1, 257, 768)  # 图像 patch token


def test_image_stage_slat_requires_prompt(fake_clip):
    path, _ = fake_clip
    cls = {"name": "x", "image": path, "image_stage": "slat"}
    with pytest.raises(ValueError):
        build_class_cond_dict(_FakePipeline(), cls, device="cpu")


def test_image_stage_ss_decouples(fake_clip):
    """ss 档：SS 侧用图像，SLAT 侧回退文本。"""
    from core.topo_field import build_filament_conds

    path, _ = fake_clip
    cls = {"name": "x", "image": path, "prompt": "p", "image_stage": "ss"}
    ss = build_class_cond_dict(_FakePipeline(), cls, device="cpu")
    assert ss["cond"].shape == (1, 257, 768)
    slat = build_filament_conds(_FakePipeline(), {"classes": [cls]}, device="cpu")
    assert slat[0].shape == (1, 77, 768)


def test_unknown_image_stage_raises(fake_clip):
    path, _ = fake_clip
    cls = {"name": "x", "image": path, "image_stage": "bogus"}
    with pytest.raises(ValueError):
        build_class_cond_dict(_FakePipeline(), cls, device="cpu")
