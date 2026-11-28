"""anchor_encoder 单测：用 fake pipeline 覆盖 cache save/load / run_solo 两条分支。

不需要 CUDA / TRELLIS 权重，纯 CPU torch。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


# 只在 torch 可用时跑；纯 CPU torch 也够。
torch = pytest.importorskip("torch")

from PIL import Image

from core import anchor_encoder


class _FakeGaussian:
    def __init__(self, tag: str):
        self.tag = tag
        self.saved_to: str | None = None

    def save_ply(self, path: str) -> None:
        self.saved_to = path
        Path(path).write_bytes(b"fake-ply")


def _make_fake_pipeline(with_solo: bool = True):
    """构造一个 fake TRELLIS pipeline，只实现 encode_anchors_to_cache 用到的 method。

    - preprocess_image: 返回同一份 RGB PIL
    - get_cond: 返回 {"cond": [1,4,8], "neg_cond": [2,4,8]}
    - sample_sparse_structure / sample_slat / decode_slat: run_solo=True 时用
    """
    pl = SimpleNamespace()
    pl.device = "cpu"

    def preprocess(img):
        return img.convert("RGB") if img.mode != "RGB" else img

    def get_cond(imgs):
        # neg_cond 有 2 行；anchor_encoder 应该切成 1 行
        return {
            "cond": torch.randn(1, 4, 8),
            "neg_cond": torch.randn(2, 4, 8),
        }

    def sample_ss(cond, num_samples, params):
        assert cond["cond"].shape[0] == 1  # solo pass
        return torch.zeros(num_samples, 3, 4, 4)

    def sample_slat(cond, coords, params):
        return torch.zeros(1, 4, 8)  # 随便

    def decode_slat(slat, formats):
        return {"gaussian": [_FakeGaussian("solo")]}

    pl.preprocess_image = MagicMock(side_effect=preprocess)
    pl.get_cond = MagicMock(side_effect=get_cond)
    pl.sample_sparse_structure = MagicMock(side_effect=sample_ss)
    pl.sample_slat = MagicMock(side_effect=sample_slat)
    pl.decode_slat = MagicMock(side_effect=decode_slat)
    return pl


def _tiny_img(tmp_path: Path, name: str, color=(255, 0, 0)) -> Path:
    p = tmp_path / f"{name}.png"
    Image.new("RGBA", (32, 32), color + (255,)).save(p)
    return p


def test_encode_writes_cache_files(tmp_path):
    """基本流程：encode 后 cond.pt / meta.json / preview.png 落盘。"""
    pl = _make_fake_pipeline()
    img_path = _tiny_img(tmp_path, "nw")

    caches = anchor_encoder.encode_anchors_to_cache(
        pipeline=pl,
        anchor_configs=[{"id": "nw", "position": [0, 0],
                         "image": str(img_path), "label": "electronic"}],
        cache_dir=str(tmp_path / "cache"),
        seed=7,
        run_solo=False,
    )

    assert "nw" in caches
    ad = Path(caches["nw"]["cache_dir"])
    assert (ad / "cond.pt").exists()
    assert (ad / "meta.json").exists()
    assert (ad / "preview.png").exists()

    # neg_cond 被切成 1 行
    assert caches["nw"]["cond"]["neg_cond"].shape[0] == 1


def test_encode_run_solo_writes_solo_ply(tmp_path):
    """run_solo=True 时应调 sample_* + decode_slat + save_ply."""
    pl = _make_fake_pipeline()
    img_path = _tiny_img(tmp_path, "se")

    caches = anchor_encoder.encode_anchors_to_cache(
        pipeline=pl,
        anchor_configs=[{"id": "se", "position": [2, 2],
                         "image": str(img_path), "label": "medieval"}],
        cache_dir=str(tmp_path / "cache"),
        seed=1,
        run_solo=True,
        solo_sampler_params={"sparse_structure": {"steps": 3, "cfg_strength": 1.0},
                             "slat": {"steps": 3, "cfg_strength": 1.0}},
    )

    pl.sample_sparse_structure.assert_called_once()
    pl.sample_slat.assert_called_once()
    pl.decode_slat.assert_called_once()
    ad = Path(caches["se"]["cache_dir"])
    assert (ad / "solo.ply").exists()


def test_encode_reuses_cache_on_second_call(tmp_path):
    """第二次调用（同 id，run_solo=False，cache 已存在）应跳过 get_cond。"""
    pl = _make_fake_pipeline()
    img_path = _tiny_img(tmp_path, "reuse")

    anchor_encoder.encode_anchors_to_cache(
        pipeline=pl,
        anchor_configs=[{"id": "r", "position": [0, 0], "image": str(img_path)}],
        cache_dir=str(tmp_path / "cache"),
        run_solo=False,
    )
    first_call_count = pl.get_cond.call_count

    pl2 = _make_fake_pipeline()  # 新 pipeline 独立计数
    # 关键：同一 cache_dir 复用
    anchor_encoder.encode_anchors_to_cache(
        pipeline=pl2,
        anchor_configs=[{"id": "r", "position": [0, 0], "image": str(img_path)}],
        cache_dir=str(tmp_path / "cache"),
        run_solo=False,
    )
    # 第二个 pipeline 上 get_cond 应该没被调（cache hit）
    assert pl2.get_cond.call_count == 0
    assert first_call_count == 1


def test_encode_rejects_missing_image(tmp_path):
    pl = _make_fake_pipeline()
    with pytest.raises(ValueError):
        anchor_encoder.encode_anchors_to_cache(
            pipeline=pl,
            anchor_configs=[{"id": "no_img", "position": [0, 0], "label": "x"}],
            cache_dir=str(tmp_path / "cache"),
        )


def test_encode_multi_anchors(tmp_path):
    pl = _make_fake_pipeline()
    imgs = [_tiny_img(tmp_path, f"a{i}") for i in range(3)]

    caches = anchor_encoder.encode_anchors_to_cache(
        pipeline=pl,
        anchor_configs=[
            {"id": f"a{i}", "position": [i, 0], "image": str(imgs[i])}
            for i in range(3)
        ],
        cache_dir=str(tmp_path / "cache"),
        run_solo=False,
    )
    assert set(caches.keys()) == {"a0", "a1", "a2"}
    assert pl.get_cond.call_count == 3
