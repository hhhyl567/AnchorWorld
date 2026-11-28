"""Phase 1a baseline — no renderer edition.

跑 MorphAny3D dual-target morphing 的核心 sampling + decode 流程，跳过所有
需要 CUDA-extension renderer（nvdiffrast / diff-gaussian-rasterization /
flexicubes/kaolin）的步骤：

- 不 render 视频（不调 render_utils.render_rot_video）
- 只 decode `formats=['gaussian']`（跳过 mesh_decoder → flexicubes → kaolin）
- 通过 sys.modules stub 让 trellis 能 import（renderer 类真正被调用会崩，
  但我们不去调）

这样可以在没装 nvdiffrast/diff-gaussian-rasterization/kaolin(cu118 wheel)的
环境下先拿到：

1. TRELLIS 底座能否加载 (imgae_cond / sparse_structure / slat_flow 三个模型)
2. Cache 生成 + dual-target sampling 的 VRAM 峰值
3. 每 phase 耗时
4. Gaussian PLY 大小

Renderer 相关的产物（mp4）等真正装完 CUDA 扩展再补。

用法
----
    conda activate smw
    ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers SPCONV_ALGO=native \\
        python -m scripts.dryrun_dual_target_no_renderer

依赖
----
- torch 2.4.0+cu118, xformers 0.0.27.post2+cu118, spconv-cu118
- StyleMorphWorld conda env `smw`（见 setup_env.sh）
- HuggingFace login + microsoft/TRELLIS-image-large 权重（首跑 ~10GB 下载）
- Code_base/MorphAny3D/assets/example_morphing/{elephant, excavator, tree}.png
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
import types
from pathlib import Path

# --- 1. stub renderer / kaolin / pytorch3d before touching trellis ------
_STUB_MODULES = [
    'nvdiffrast', 'nvdiffrast.torch', 'diff_gaussian_rasterization',
    'kaolin', 'kaolin.utils', 'kaolin.utils.testing',
    'pytorch3d', 'pytorch3d.loss',
]
for _name in _STUB_MODULES:
    if _name not in sys.modules:
        sys.modules[_name] = types.ModuleType(_name)
# concrete attrs that source code does `from x import y`
sys.modules['kaolin.utils.testing'].check_tensor = lambda *a, **k: True
sys.modules['pytorch3d.loss'].chamfer_distance = lambda *a, **k: (None, None)

os.environ.setdefault("SPCONV_ALGO", "native")
os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
_ROOT_PARENT = ROOT.parent
BASE = next((_ROOT_PARENT / c for c in ("Code_base", "Base_code") if (_ROOT_PARENT / c).is_dir()),
            _ROOT_PARENT / "Code_base")
MORPH_ROOT = BASE / "MorphAny3D"
sys.path.insert(0, str(MORPH_ROOT))

DRY_OUT = ROOT / "outputs" / "dryrun_dual_target_no_renderer"
DRY_OUT.mkdir(parents=True, exist_ok=True)
REPORT_MD = DRY_OUT / "baseline_report.md"


def _vram_snapshot(tag: str) -> dict:
    import torch
    if not torch.cuda.is_available():
        return {"tag": tag, "cuda": False}
    return {
        "tag": tag,
        "cuda": True,
        "allocated_gb": torch.cuda.memory_allocated() / 1024**3,
        "reserved_gb": torch.cuda.memory_reserved() / 1024**3,
        "max_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3,
    }


def _reset_vram_peak():
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _file_size_mb(path: str) -> float:
    return Path(path).stat().st_size / 1024**2


def main():
    import torch
    from PIL import Image

    prev_cwd = os.getcwd()
    os.chdir(MORPH_ROOT)
    try:
        # trellis import happens AFTER stubs are set (guaranteed by module top).
        from trellis.pipelines import TrellisImageTo3DPipeline
        from trellis.utils import morphing_utils

        stats: list[dict] = []
        vram_log: list[dict] = []
        SEED = 0

        t0 = time.perf_counter()
        _reset_vram_peak()
        # Prefer a local mirror if it's been pre-populated — avoids hf-mirror.com
        # trying to serve slat_flow via Xet CDN, which returns 401 for the
        # public unauthenticated request path.
        local_repo = "/root/gpufree-data/models/TRELLIS-image-large"
        repo_arg = local_repo if Path(local_repo, "pipeline.json").is_file() and \
            all(Path(local_repo, "ckpts", f).is_file() for f in [
                "ss_dec_conv3d_16l8_fp16.safetensors",
                "ss_flow_img_dit_L_16l8_fp16.safetensors",
                "slat_dec_gs_swin8_B_64l8gs32_fp16.safetensors",
                "slat_dec_rf_swin8_B_64l8r16_fp16.safetensors",
                "slat_dec_mesh_swin8_B_64l8m256c_fp16.safetensors",
                "slat_flow_img_dit_L_64l8p2_fp16.safetensors",
            ]) else "microsoft/TRELLIS-image-large"
        print(f"[dryrun] loading pipeline from: {repo_arg}")
        pipeline = TrellisImageTo3DPipeline.from_pretrained(repo_arg)
        pipeline.cuda()
        stats.append({"phase": "pipeline_init", "elapsed_s": time.perf_counter() - t0})
        vram_log.append(_vram_snapshot("after_pipeline_init"))

        tmp_name = ["typical_creature_elephant.png", "typical_vehicle_excavator.png", "Christmas_tree.png"]
        # Ensure RGBA with a real alpha channel to bypass rembg (avoids network
        # download of u2net.onnx which is flaky in this env). Palette/RGB
        # inputs are converted; already-RGBA-with-alpha stays untouched.
        def _load_rgba(p):
            im = Image.open(p)
            if im.mode == 'RGBA':
                import numpy as _np
                a = _np.array(im)[:, :, 3]
                if not (a == 255).all():
                    return im
            im = im.convert('RGBA')
            return im
        src_img = _load_rgba(f"./assets/example_morphing/{tmp_name[0]}")
        tar_img = _load_rgba(f"./assets/example_morphing/{tmp_name[1]}")
        dual_tar_img = _load_rgba(f"./assets/example_morphing/{tmp_name[2]}")

        save_dir_path = "./outputs"
        src_name, tar_name, dual_tar_name = (Path(tmp_name[i]).stem for i in range(3))

        def cache_paths(name):
            base = Path(save_dir_path) / "cache" / name
            cache = base / "cache"
            base.mkdir(parents=True, exist_ok=True)
            cache.mkdir(parents=True, exist_ok=True)
            return str(base), str(cache)

        src_save_path, src_cache = cache_paths(src_name)
        tar_save_path, tar_cache = cache_paths(tar_name)
        dual_save_path, dual_cache = cache_paths(dual_tar_name)

        # ---- Per-anchor cache ---- (bypass run_morphing_cache to skip render_rot_video)
        for img, cache_path, base_path, name, ref_img in [
            (src_img, src_cache, src_save_path, src_name, tar_img),
            (tar_img, tar_cache, tar_save_path, tar_name, src_img),
            (dual_tar_img, dual_cache, dual_save_path, dual_tar_name, src_img),
        ]:
            sentinel = Path(cache_path) / "slat_init.pt"
            phase = f"cache_{name}"
            if sentinel.exists():
                stats.append({"phase": phase, "elapsed_s": 0.0, "skipped": True})
                continue
            _reset_vram_peak()
            t = time.perf_counter()
            params = {
                "save_cache_path": cache_path,
                "init_morphing_flag": False,
                "ss_mca_flag": False,
                "slat_mca_flag": False,
                "ss_tfsa_flag": False,
                "slat_tfsa_flag": False,
                "oc_flag": False,
            }
            # inline replacement of run_morphing_cache without render_rot_video.
            morphing_utils.seed_everything(SEED)
            with torch.no_grad():
                outputs = pipeline.run_morphing(
                    src_img=img, tar_img=ref_img,
                    morphing_params=params, seed=SEED,
                    formats=['gaussian'],  # skip mesh_decoder (needs kaolin/flexicubes)
                )
            gauss = outputs['gaussian'][0]
            ply_path = Path(base_path) / f"{name}_gaussian.ply"
            gauss.save_ply(str(ply_path))
            stats.append({
                "phase": phase, "elapsed_s": time.perf_counter() - t, "skipped": False,
                "ply_mb": _file_size_mb(str(ply_path)),
            })
            vram_log.append(_vram_snapshot(f"after_{phase}"))

        # ---- Final dual-target morphing ----
        _reset_vram_peak()
        t = time.perf_counter()
        name = src_name + "+" + tar_name
        save_path = os.path.join(save_dir_path, "dual_target_3Dmorphing", name)
        save_cache_path = os.path.join(save_path, "cache")
        os.makedirs(save_cache_path, exist_ok=True)
        morphing_params = {
            "morphing_num": 50,
            "src_load_cache_path": src_cache,
            "tar_load_cache_path": tar_cache,
            "init_morphing_flag": False,
            "ss_mca_flag": True,
            "slat_mca_flag": True,
            "ss_tfsa_flag": True,
            "slat_tfsa_flag": True,
            "oc_flag": False,
            "save_cache_path": save_cache_path,
            "dual_tar_img": dual_tar_img,
            "dual_tar_load_cache_path": dual_cache,
            "rm_cache": True,
        }
        # only run one intermediate slice (alpha=0.5) — full 50-step loop would
        # take ~50 × per-slice-time. Enough to prove sampler + decoder + VRAM.
        import numpy as np
        alpha_array = np.linspace(1, 0, morphing_params["morphing_num"])
        morphing_params["alpha"] = alpha_array[morphing_params["morphing_num"] // 2]
        morphing_params["morphing_idx"] = morphing_params["morphing_num"] // 2
        morphing_params["tfsa_cache_idx"] = morphing_params["morphing_idx"] - 1
        morphing_params["tfsa_alpha"] = 0.8

        morphing_utils.seed_everything(SEED)
        with torch.no_grad():
            outputs = pipeline.run_morphing(
                src_img=src_img, tar_img=tar_img,
                morphing_params=morphing_params, seed=SEED,
                formats=['gaussian'],
            )
        gauss = outputs['gaussian'][0]
        os.makedirs(save_path, exist_ok=True)
        ply_path = Path(save_path) / f"{name}_alpha0.5_gaussian.ply"
        gauss.save_ply(str(ply_path))
        stats.append({
            "phase": "dual_target_slice_alpha0.5", "elapsed_s": time.perf_counter() - t,
            "ply_mb": _file_size_mb(str(ply_path)),
        })
        vram_log.append(_vram_snapshot("after_dual_target_slice"))

        output_files = []
        for pattern in ("*.ply",):
            for fp in glob.glob(os.path.join(save_path, "**", pattern), recursive=True):
                output_files.append({"path": os.path.relpath(fp, MORPH_ROOT), "size_mb": _file_size_mb(fp)})
        for name_only in [src_name, tar_name, dual_tar_name]:
            _cand = list(Path(save_dir_path).glob(f"cache/{name_only}/*.ply"))
            for fp in _cand:
                output_files.append({"path": os.path.relpath(str(fp), MORPH_ROOT), "size_mb": _file_size_mb(str(fp))})

        report = {
            "seed": SEED,
            "morph_root": str(MORPH_ROOT),
            "final_save_path": os.path.relpath(save_path, MORPH_ROOT),
            "stubs": _STUB_MODULES,
            "note": "renderer-bypass edition; skipped mp4 video, only gaussian PLY",
            "phases": stats,
            "vram": vram_log,
            "outputs": output_files,
            "total_elapsed_s": sum(s.get("elapsed_s", 0.0) for s in stats),
        }

    finally:
        os.chdir(prev_cwd)

    json_path = DRY_OUT / "baseline_report.json"
    json_path.write_text(json.dumps(report, indent=2))

    lines = [
        "# Phase 1a Baseline (no-renderer edition)",
        "",
        f"- seed: {report['seed']}",
        f"- final_save_path: `{report['final_save_path']}`",
        f"- total_elapsed: {report['total_elapsed_s']:.1f}s",
        f"- note: {report['note']}",
        f"- stubbed: {', '.join(_STUB_MODULES)}",
        "",
        "## Phases",
        "",
        "| phase | elapsed (s) | skipped | ply MB |",
        "|-------|-------------|---------|--------|",
    ]
    for s in stats:
        lines.append(
            f"| {s['phase']} | {s.get('elapsed_s', 0):.2f} | "
            f"{s.get('skipped', '-')} | {s.get('ply_mb', '-')} |"
        )
    lines += ["", "## VRAM", "", "| tag | allocated GB | reserved GB | peak GB |",
              "|-----|--------------|-------------|---------|"]
    for v in vram_log:
        if not v.get("cuda"):
            continue
        lines.append(
            f"| {v['tag']} | {v['allocated_gb']:.2f} | {v['reserved_gb']:.2f} | {v['max_allocated_gb']:.2f} |"
        )
    lines += ["", "## Outputs", "", "| file | size (MB) |", "|------|-----------|"]
    for f in output_files:
        lines.append(f"| `{f['path']}` | {f['size_mb']:.2f} |")
    REPORT_MD.write_text("\n".join(lines) + "\n")

    print(f"\n[dryrun-no-renderer] report: {REPORT_MD}")
    print(f"[dryrun-no-renderer] json:   {json_path}")


if __name__ == "__main__":
    main()
