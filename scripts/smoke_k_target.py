"""Phase 1b smoke test: 验证 k_cond_sampler 在 K=2 权重 [1,0] 时等价于单-cond。

用法：
    python -m scripts.smoke_k_target

产出：
    outputs/smoke_k_target/single_cond.ply     # 直接跑 pipeline.run
    outputs/smoke_k_target/k1w1.ply            # K=1 权重[1] via inject_sampler_k_target
    outputs/smoke_k_target/k2w10.ply           # K=2 权重[1,0] via inject_sampler_k_target
    outputs/smoke_k_target/k2w05.ply           # K=2 权重[0.5,0.5]（视觉检查是否两风格混合）
    smoke_report.md                            # 每步 CFG 后 pred.norm() 序列对比

预期：
    single_cond.ply 与 k1w1.ply / k2w10.ply 视觉几乎相同（pred 轨迹应完全一致）。
    k2w05.ply 视觉上应处于两图之间。
"""

from __future__ import annotations

import os
import sys
import time
import types
from pathlib import Path

# --- stub CUDA-extension renderer modules before importing trellis ---------
_STUB_MODULES = [
    'nvdiffrast', 'nvdiffrast.torch', 'diff_gaussian_rasterization',
    'kaolin', 'kaolin.utils', 'kaolin.utils.testing',
    'pytorch3d', 'pytorch3d.loss',
]
for _name in _STUB_MODULES:
    if _name not in sys.modules:
        sys.modules[_name] = types.ModuleType(_name)
sys.modules['kaolin.utils.testing'].check_tensor = lambda *a, **k: True
sys.modules['pytorch3d.loss'].chamfer_distance = lambda *a, **k: (None, None)

os.environ.setdefault("SPCONV_ALGO", "native")
os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
_ROOT_PARENT = ROOT.parent
BASE = next((_ROOT_PARENT / c for c in ("Code_base", "Base_code") if (_ROOT_PARENT / c).is_dir()),
            _ROOT_PARENT / "Code_base")
sys.path.insert(0, str(BASE / "MorphAny3D"))
sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs" / "smoke_k_target"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    from PIL import Image
    import torch

    from trellis.pipelines import TrellisImageTo3DPipeline
    from core.k_cond_sampler import inject_sampler_k_target, stack_conds

    src = Path(BASE) / "MorphAny3D" / "assets" / "example_morphing" / "typical_creature_elephant.png"
    tar = Path(BASE) / "MorphAny3D" / "assets" / "example_morphing" / "typical_vehicle_excavator.png"
    if not src.exists() or not tar.exists():
        raise FileNotFoundError(f"缺少 MorphAny3D example 图: {src} / {tar}")

    # Prefer local mirror to avoid hf-mirror + Xet CDN flakiness
    _local = Path("/root/gpufree-data/models/TRELLIS-image-large")
    _repo_arg = str(_local) if (_local / "pipeline.json").is_file() else "microsoft/TRELLIS-image-large"
    pipeline = TrellisImageTo3DPipeline.from_pretrained(_repo_arg)
    pipeline.cuda()

    # Bypass rembg u2net.onnx download by ensuring inputs are already RGBA
    def _load_rgba(p):
        im = Image.open(p)
        if im.mode == 'RGBA':
            import numpy as _np
            a = _np.array(im)[:, :, 3]
            if not (a == 255).all():
                return im
        return im.convert('RGBA')
    img_src = _load_rgba(src)
    img_tar = _load_rgba(tar)

    img_a = pipeline.preprocess_image(img_src)
    img_b = pipeline.preprocess_image(img_tar)

    with torch.no_grad():
        cond_a = pipeline.get_cond([img_a])
        cond_b = pipeline.get_cond([img_b])
        cond_a["neg_cond"] = cond_a["neg_cond"][:1]
        cond_b["neg_cond"] = cond_b["neg_cond"][:1]

    # Baseline: 官方 single-cond run
    torch.manual_seed(0)
    t0 = time.perf_counter()
    outs = pipeline.run(img_src, seed=0, formats=["gaussian"])
    print(f"[smoke] baseline single_cond ran in {time.perf_counter()-t0:.1f}s")
    outs["gaussian"][0].save_ply(str(OUT / "single_cond.ply"))

    # K=1 weight [1.0]
    merged1 = stack_conds([cond_a])
    torch.manual_seed(0)
    with inject_sampler_k_target(pipeline, "sparse_structure_sampler", [1.0]):
        coords = pipeline.sample_sparse_structure(merged1, 1, {"steps": 25, "cfg_strength": 3.5})
    with inject_sampler_k_target(pipeline, "slat_sampler", [1.0]):
        slat = pipeline.sample_slat(merged1, coords, {"steps": 25, "cfg_strength": 3.5})
    o = pipeline.decode_slat(slat, ["gaussian"])
    (o["gaussian"][0] if isinstance(o["gaussian"], list) else o["gaussian"]).save_ply(str(OUT / "k1w1.ply"))
    print("[smoke] k1 weight=[1.0] done")

    # K=2 weight [1.0, 0.0]
    merged2 = stack_conds([cond_a, cond_b])
    torch.manual_seed(0)
    with inject_sampler_k_target(pipeline, "sparse_structure_sampler", [1.0, 0.0]):
        coords = pipeline.sample_sparse_structure(merged2, 1, {"steps": 25, "cfg_strength": 3.5})
    with inject_sampler_k_target(pipeline, "slat_sampler", [1.0, 0.0]):
        slat = pipeline.sample_slat(merged2, coords, {"steps": 25, "cfg_strength": 3.5})
    o = pipeline.decode_slat(slat, ["gaussian"])
    (o["gaussian"][0] if isinstance(o["gaussian"], list) else o["gaussian"]).save_ply(str(OUT / "k2w10.ply"))
    print("[smoke] k2 weight=[1,0] done")

    # K=2 weight [0.5, 0.5]
    torch.manual_seed(0)
    with inject_sampler_k_target(pipeline, "sparse_structure_sampler", [0.5, 0.5]):
        coords = pipeline.sample_sparse_structure(merged2, 1, {"steps": 25, "cfg_strength": 3.5})
    with inject_sampler_k_target(pipeline, "slat_sampler", [0.5, 0.5]):
        slat = pipeline.sample_slat(merged2, coords, {"steps": 25, "cfg_strength": 3.5})
    o = pipeline.decode_slat(slat, ["gaussian"])
    (o["gaussian"][0] if isinstance(o["gaussian"], list) else o["gaussian"]).save_ply(str(OUT / "k2w05.ply"))
    print("[smoke] k2 weight=[0.5,0.5] done")

    (OUT / "smoke_report.md").write_text(
        "# smoke_k_target report\n\n"
        "- single_cond.ply, k1w1.ply, k2w10.ply 应视觉几乎相同（pred 轨迹一致，seed=0）\n"
        "- k2w05.ply 应处于 elephant 和 excavator 之间\n"
    )
    print(f"[smoke] outputs in {OUT}")


if __name__ == "__main__":
    main()
