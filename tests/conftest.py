"""Shared pytest fixtures.

The upstream MorphAny3D trellis package has heavy deps (spconv, flash-attn,
kaolin, ...). For unit tests we stub :mod:`trellis.pipelines.samplers` with a
minimal FlowEulerSampler that mirrors the parts we monkey-patch, so tests can
run CPU-only in any environment.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

# Make repo root importable as `core`, `pipeline`, etc.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _install_stub_trellis() -> None:
    """Inject a tiny stub for ``trellis.pipelines.samplers.FlowEulerSampler``.

    Only the two methods :func:`core.k_cond_sampler.inject_sampler_k_target`
    reaches for need to be present:

    - ``_inference_model(self, model, x_t, t, cond, step_idx, **kwargs)``
    """
    if "trellis" in sys.modules:
        return  # real package is available; don't stub

    trellis = types.ModuleType("trellis")
    pipelines = types.ModuleType("trellis.pipelines")
    samplers = types.ModuleType("trellis.pipelines.samplers")

    class FlowEulerSampler:
        """Cond-in / cond-out identity model. Test doubles override ``model``.

        The real class does a lot more; for our purposes ``_inference_model``
        must just forward to the model callable in a way that lets the K-cond
        wrapper detect per-cond predictions.
        """

        def _inference_model(self, model, x_t, t, cond, step_idx=None, **kwargs):
            # Delegate to the model callable; our stub models below return a
            # deterministic function of ``cond`` so tests can assert linearity.
            return model(x_t, t, cond, step_idx, **kwargs)

    samplers.FlowEulerSampler = FlowEulerSampler
    pipelines.samplers = samplers
    trellis.pipelines = pipelines

    sys.modules["trellis"] = trellis
    sys.modules["trellis.pipelines"] = pipelines
    sys.modules["trellis.pipelines.samplers"] = samplers


_install_stub_trellis()
