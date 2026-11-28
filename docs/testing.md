# Testing

CPU-only unit tests validate the training-free morphing kernel and the
post-morph pipeline (blend, splat conversion, viewer). GPU/TRELLIS-dependent
paths are exercised by `scripts/smoke_k_target.py` and `scripts/dryrun_dual_target.py`.

## Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pillow plyfile pytest easydict tqdm
```

The tests inject a stub for `trellis.pipelines.samplers.FlowEulerSampler` in
`tests/conftest.py`, so the real TRELLIS package is **not** required. When it
is available (e.g. inside the `smw` conda env), the stub is skipped and the
real class is used.

## Run

```bash
cd StyleMorphWorld
python -m pytest tests/ -v
```

Expected: **46 passed** in ~2s.

## What's covered

| File | Focus |
|------|-------|
| `test_k_cond_sampler.py` | Weighted-blend math (`pred = Σ w_i · pred_i`), CFG interval, uncond forward is done once, monkey-patch cleanup, K-mismatch assertion — **the core creative claim of this project**. |
| `test_tile_grid.py` | Barycentric / softmax-RBF weights; anchor one-hot; edge & center; ordering; renormalization. |
| `test_slat_utils.py` | anchor cache save/load roundtrip; PLY → `.splat` 32B/point layout; importance-based sort. |
| `test_blend_wrapper.py` | 3×3 tile concat with correct translation; missing-tile error; grid_info.json. |
| `test_per_tile_morph.py` | anchor-solo reuse path; `single_cond_threshold` collapse; weight pruning + normalization; per-tile seed offset; `tile_info.json` schema. |
| `test_e2e_smoke.py` | 9 fake tile PLYs → blend → splat → HTTP viewer end-to-end; also verifies `/asset/` path-traversal guard. |

## What's not covered (needs GPU)

- `run_k_target_morphing` full pass on real TRELLIS (needs spconv + flash-attn)
- Anchor image encoding (needs DINOv2 + `microsoft/TRELLIS-image-large` weights)
- FLUX + ControlNet anchor generation
- SynCity `merge_gaussians` stitching path (needs Blender + FLUX server)

Those live under `scripts/`. Run them on an A6000-class box with the `smw`
conda env active.
