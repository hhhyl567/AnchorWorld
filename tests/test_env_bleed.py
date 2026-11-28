"""env_bleed 时刻表单测：概念组权重按 β(t) 回退给本地环境速度。"""

import pytest

from core.anchorworld.world_multidiffusion import (
    ENV_BLEED_DEFAULT,
    _env_bleed_beta,
    _resolve_env_bleed_cfg,
)


def test_env_bleed_disabled_by_default():
    assert _env_bleed_beta(None, 0.8) == 0.0
    assert _env_bleed_beta({}, 0.8) == 0.0
    assert _env_bleed_beta({"strength": 0.0}, 0.8) == 0.0


def test_env_bleed_ramp():
    cfg = {"strength": 0.4, "t_lo": 0.3, "t_hi": 1.0}
    # 高 t（布局期）全量渗透；低 t（细节期）纯概念；中间线性。
    assert _env_bleed_beta(cfg, 1.0) == pytest.approx(0.4)
    assert _env_bleed_beta(cfg, 0.9) == pytest.approx(0.4 * (0.6 / 0.7))
    assert _env_bleed_beta(cfg, 0.3) == 0.0
    assert _env_bleed_beta(cfg, 0.0) == 0.0


def test_env_bleed_bad_window_rejected():
    with pytest.raises(ValueError):
        _env_bleed_beta({"strength": 0.3, "t_lo": 0.8, "t_hi": 0.2}, 0.5)


def test_env_bleed_bare_strength_defaults_full_range():
    # 定档后只写 strength 等于全时段斜坡 β(t)=s·t（demo14 证明高 t 窗口无效）。
    assert _env_bleed_beta({"strength": 0.5}, 1.0) == pytest.approx(0.5)
    assert _env_bleed_beta({"strength": 0.5}, 0.5) == pytest.approx(0.25)
    assert _env_bleed_beta({"strength": 0.5}, 0.0) == 0.0


def test_resolve_env_bleed_default_when_absent():
    cfg = _resolve_env_bleed_cfg({})
    assert cfg == ENV_BLEED_DEFAULT
    assert cfg is not ENV_BLEED_DEFAULT  # 返回副本，调用方可改
    assert _env_bleed_beta(cfg, 1.0) == pytest.approx(0.45)
    assert _env_bleed_beta(cfg, 0.5) == pytest.approx(0.225)


def test_resolve_env_bleed_explicit_off():
    assert _resolve_env_bleed_cfg({"env_bleed": None}) is None
    assert _env_bleed_beta(_resolve_env_bleed_cfg({"env_bleed": {"strength": 0}}), 0.5) == 0.0


def test_resolve_env_bleed_explicit_value_kept():
    custom = {"strength": 0.6, "t_lo": 0.2, "t_hi": 0.9}
    assert _resolve_env_bleed_cfg({"env_bleed": custom}) is custom
