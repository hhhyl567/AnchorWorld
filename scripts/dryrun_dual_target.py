"""Phase 1a: dry-run MorphAny3D 的 dual-target 3D morphing 示例，采集 baseline。

用途
----
在实现 K-cond sampler 之前，先跑一次 MorphAny3D 官方 `example_dual_target_3Dmorphing.py`
的等价流程，采集：

- 每阶段耗时（src cache / tar cache / dual cache / final morph）
- VRAM 峰值 (`torch.cuda.max_memory_allocated`)
- 输出 .ply / .glb / .mp4 大小
- 采样 pred norm 曲线（若开 --profile-pred）

产物写到 `StyleMorphWorld/outputs/dryrun_dual_target/baseline_report.md`，
后续 K-cond 实现在 K=2 权重 `[1, 0]` 下的行为应与这份 baseline 一致。

用法
----
    cd /home/lionheart/Project/3DGeneration/StyleMorphWorld
    python -m scripts.dryrun_dual_target

依赖
----
- MorphAny3D 已按 setup.sh 装好（Base_code/MorphAny3D/setup.sh）
- HuggingFace 已登录，`microsoft/TRELLIS-image-large` 权重可下载
- Base_code/MorphAny3D/assets/example_morphing/{elephant, excavator, tree}.png 存在
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# 让子进程/import 都能找到 MorphAny3D。放在最前面，早于所有第三方 import。
os.environ.setdefault("SPCONV_ALGO", "native")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Auto-detect upstream repos dir; historical name is Base_code, current is Code_base.
_ROOT_PARENT = ROOT.parent
BASE = next((_ROOT_PARENT / c for c in ("Code_base", "Base_code") if (_ROOT_PARENT / c).is_dir()),
            _ROOT_PARENT / "Code_base")
MORPH_ROOT = BASE / "MorphAny3D"

# 注入 MorphAny3D 的 sys.path（其 trellis 模块打包在 repo 内，非全局包）
sys.path.insert(0, str(ROOT))  # allow `import core._env`
sys.path.insert(0, str(MORPH_ROOT))

# core._env 负责：
#   - MorphAny3D / syncity / TRELLIS / ControlNet sys.path 注入
#   - renderer stub（本机已装 nvdiffrast + diff_gaussian_rasterization -> 走真的）
#   - torch.hub 本地 dinov2 patch
#   - resolve_trellis_repo() 优先本地权重
from core import _env as _smw_env  # noqa: F401  side-effects only

DRY_OUT = ROOT / "outputs" / "dryrun_dual_target"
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
    from PIL import Image

    def _load_rgba(path: str):
        """Force RGBA to skip rembg u2net.onnx download (see Build4)."""
        img = Image.open(path)
        if img.mode in ("P", "RGB"):
            img = img.convert("RGBA")
        return img

    # MorphAny3D 内部用相对路径 ./assets 和 ./outputs，chdir 进 repo。
    prev_cwd = os.getcwd()
    os.chdir(MORPH_ROOT)
    try:
        from trellis.pipelines import TrellisImageTo3DPipeline
        from trellis.utils.morphing_utils import run_morphing, run_morphing_cache

        stats: list[dict] = []
        vram_log: list[dict] = []
        SEED = 0

        t0 = time.perf_counter()
        _reset_vram_peak()
        pipeline = TrellisImageTo3DPipeline.from_pretrained(_smw_env.resolve_trellis_repo())
        pipeline.cuda()
        stats.append({"phase": "pipeline_init", "elapsed_s": time.perf_counter() - t0})
        vram_log.append(_vram_snapshot("after_pipeline_init"))

        tmp_name = ["typical_creature_elephant.png", "typical_vehicle_excavator.png", "Christmas_tree.png"]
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

        # Per-anchor cache 生成（跳过已存在）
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
            run_morphing_cache(pipeline, img, ref_img, params, SEED, base_path, name)
            stats.append({"phase": phase, "elapsed_s": time.perf_counter() - t, "skipped": False})
            vram_log.append(_vram_snapshot(f"after_{phase}"))

        # Final dual-target morphing
        _reset_vram_peak()
        t = time.perf_counter()
        name = src_name + "+" + tar_name
        save_path = os.path.join(save_dir_path, "dual_target_3Dmorphing", name)
        save_cache_path = os.path.join(save_path, "cache")
        os.makedirs(save_cache_path, exist_ok=True)
        morphing_params = {
            # Build7: 50 → 6 to fit into 50GB container mem. MorphAny3D 的
            # run_morphing 会把 (morphing_num-2) 段 1024×1024×3 uint8 视频全
            # 累积在 Python list（gs + mesh 各一份），50 段约 33GB RAM
            # → cgroup OOM。dryrun 只需验证 pipeline 通路，取 6 段足够。
            "morphing_num": int(os.environ.get("SMW_MORPHING_NUM", "6")),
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
        }
        run_morphing(pipeline, src_img, tar_img, morphing_params, SEED, save_path, name)
        stats.append({"phase": "dual_target_morphing", "elapsed_s": time.perf_counter() - t})
        vram_log.append(_vram_snapshot("after_dual_target"))

        # 收集输出物大小
        output_files = []
        for pattern in ("*.ply", "*.glb", "*.mp4"):
            for fp in glob.glob(os.path.join(save_path, "**", pattern), recursive=True):
                output_files.append({"path": os.path.relpath(fp, MORPH_ROOT), "size_mb": _file_size_mb(fp)})

        report = {
            "seed": SEED,
            "morph_root": str(MORPH_ROOT),
            "final_save_path": os.path.relpath(save_path, MORPH_ROOT),
            "phases": stats,
            "vram": vram_log,
            "outputs": output_files,
            "total_elapsed_s": sum(s.get("elapsed_s", 0.0) for s in stats),
        }

    finally:
        os.chdir(prev_cwd)

    # 写 JSON + Markdown 到 StyleMorphWorld/outputs/dryrun_dual_target/
    json_path = DRY_OUT / "baseline_report.json"
    json_path.write_text(json.dumps(report, indent=2))

    lines = ["# Phase 1a Dry-Run Baseline", "", f"- seed: {report['seed']}",
             f"- final_save_path: `{report['final_save_path']}`",
             f"- total_elapsed: {report['total_elapsed_s']:.1f}s", "", "## Phases", "",
             "| phase | elapsed (s) | skipped |", "|-------|-------------|---------|"]
    for s in stats:
        lines.append(f"| {s['phase']} | {s.get('elapsed_s', 0):.2f} | {s.get('skipped', '-')} |")
    lines += ["", "## VRAM", "", "| tag | allocated GB | reserved GB | peak GB |",
              "|-----|--------------|-------------|---------|"]
    for v in vram_log:
        if not v.get("cuda"):
            continue
        lines.append(f"| {v['tag']} | {v['allocated_gb']:.2f} | {v['reserved_gb']:.2f} | {v['max_allocated_gb']:.2f} |")
    lines += ["", "## Outputs", "", "| file | size (MB) |", "|------|-----------|"]
    for f in output_files:
        lines.append(f"| `{f['path']}` | {f['size_mb']:.2f} |")
    REPORT_MD.write_text("\n".join(lines) + "\n")

    print(f"\n[dryrun] report written: {REPORT_MD}")
    print(f"[dryrun] json written:   {json_path}")


if __name__ == "__main__":
    main()
