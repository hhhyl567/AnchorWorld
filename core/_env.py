"""
Code_base sys.path 注入 —— 让 StyleMorphWorld 能直接 `import trellis`,
`from syncity import blend_gaussians` 等，而不修改 Code_base/。

用法：
    from core import _env  # 必须先 import，才能 import 下面的模块
    import trellis
    from trellis.pipelines import TrellisImageTo3DPipeline

Invariant：
- 优先使用 MorphAny3D 里的 trellis 包（它是 TRELLIS 的 fork，含 morphing 扩展）
- SynCity 的 blend_gaussians 从 syncity 包导入
- 上游 repo 目录名兼容 `Code_base/`（当前）与 `Base_code/`（历史文档）
- 不引入循环 import；只在包首次加载时执行一次
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
# Candidate names for the upstream repos dir. The repo is called `Code_base`
# on disk right now; keep the historical `Base_code` name as a fallback so
# older setup docs still work.
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
_CANDIDATES = ["Code_base", "Base_code"]
BASE_CODE = next(
    (os.path.join(_ROOT, c) for c in _CANDIDATES if os.path.isdir(os.path.join(_ROOT, c))),
    os.path.join(_ROOT, _CANDIDATES[0]),  # default even if missing (for error msgs)
)

# 顺序很重要：MorphAny3D 的 trellis 优先（含 morphing hook）。
# 用 reversed()：每次 insert(0) 都把当前项塞到最前 —— 最终 sys.path 顺序
# 与 _INJECT_PATHS 一致（MorphAny3D → syncity → TRELLIS → ControlNet）。
_INJECT_PATHS = [
    os.path.join(BASE_CODE, "MorphAny3D"),
    os.path.join(BASE_CODE, "syncity"),
    os.path.join(BASE_CODE, "TRELLIS"),   # fallback，通常不会被解析到
    os.path.join(BASE_CODE, "ControlNet"),
]

# Idempotent: if a path is already in sys.path (e.g. inserted by a caller
# script before `from core import _env`), remove it first so we can re-insert
# at the front in the intended order. Skipping duplicates would leave those
# paths *behind* the ones we insert here, breaking `import trellis` when
# MorphAny3D happens to have been inserted by the caller (syncity/trellis
# lacks `utils.morphing_utils`; MorphAny3D's has it).
for _p in reversed(_INJECT_PATHS):
    if not os.path.isdir(_p):
        continue
    while _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

# 环境变量：SPCONV native 更稳（MorphAny3D example 里都设了）
os.environ.setdefault("SPCONV_ALGO", "native")
# xformers 后端（cu118 环境无 flash-attn；MorphAny3D 默认走 flash-attn 会崩）
os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")

# ---- Stub CUDA-extension renderer modules ---------------------------------
# 若环境里没装 nvdiffrast / diff_gaussian_rasterization / kaolin(cu118) /
# pytorch3d，import trellis 会挂。这里按模块存在性**逐个 stub**：装了的走真的，
# 缺的补 stub。避免"全 stub" 时装了 nvdiffrast 却还被空模块 shadow。
# 显式 SMW_DISABLE_RENDERER=1 可强制全 stub（回退到 Build4 行为）。
import importlib as _importlib
import types as _types

_STUB_SPECS = [
    ("nvdiffrast", None),
    ("nvdiffrast.torch", None),
    ("diff_gaussian_rasterization", None),
    ("kaolin", None),
    ("kaolin.utils", None),
    ("kaolin.utils.testing", {"check_tensor": lambda *a, **k: True}),
    ("pytorch3d", None),
    ("pytorch3d.loss", {"chamfer_distance": lambda *a, **k: (None, None)}),
]

_force_stub = bool(os.environ.get("SMW_DISABLE_RENDERER"))

for _name, _attrs in _STUB_SPECS:
    if _name in sys.modules:
        continue
    _use_stub = _force_stub
    if not _force_stub:
        try:
            _importlib.import_module(_name)
        except Exception:
            _use_stub = True
    if _use_stub:
        _mod = _types.ModuleType(_name)
        if _attrs:
            for _k, _v in _attrs.items():
                setattr(_mod, _k, _v)
        sys.modules[_name] = _mod

# 本地 TRELLIS 权重镜像（避免 hf-mirror Xet CDN 401 / 慢）。
# 完整 6 个 safetensors 全在时，`build_world` / `smoke_k_target` / dryrun 都会走这里。
TRELLIS_LOCAL_DIR = "/root/gpufree-data/models/TRELLIS-image-large"
_TRELLIS_CKPTS = [
    "ss_dec_conv3d_16l8_fp16.safetensors",
    "ss_flow_img_dit_L_16l8_fp16.safetensors",
    "slat_dec_gs_swin8_B_64l8gs32_fp16.safetensors",
    "slat_dec_rf_swin8_B_64l8r16_fp16.safetensors",
    "slat_dec_mesh_swin8_B_64l8m256c_fp16.safetensors",
    "slat_flow_img_dit_L_64l8p2_fp16.safetensors",
]


def resolve_trellis_repo(env_default: str = "microsoft/TRELLIS-image-large") -> str:
    """若本地镜像完整，返回本地绝对路径；否则返回 HF repo id。"""
    _p = TRELLIS_LOCAL_DIR
    if os.path.isfile(os.path.join(_p, "pipeline.json")) and all(
        os.path.isfile(os.path.join(_p, "ckpts", f)) for f in _TRELLIS_CKPTS
    ):
        return _p
    return env_default


# ---- Local torch.hub load for dinov2 (avoid github ratelimit / disconnect) --
# `_init_image_cond_model` 里写死 `torch.hub.load('facebookresearch/dinov2', ...)`。
# 首次 load 时 torch.hub 会去 github 检查 ref -> 国内经常被断链。既然本地
# `~/.cache/torch/hub/facebookresearch_dinov2_main` 已存在，就直接 patch 成 local。
def _patch_torch_hub_local_dinov2() -> None:
    # torch.hub 用 $TORCH_HOME/hub（默认 ~/.cache/torch/hub）。这里两个都试，
    # 兼容 build3 老路径 (~/.cache/torch) 和 build5 mv 后的大盘路径
    # ($TORCH_HOME=/root/gpufree-data/caches/torch/)。
    _candidates = []
    _th = os.environ.get("TORCH_HOME")
    if _th:
        _candidates.append(os.path.join(_th, "hub", "facebookresearch_dinov2_main"))
    _candidates.append(os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main"))
    _hub_dir = next((p for p in _candidates if os.path.isdir(p)), None)
    if _hub_dir is None:
        return
    try:
        import torch.hub as _hub  # type: ignore
    except Exception:
        return
    _orig_load = _hub.load

    def _local_load(repo_or_dir, model, *args, **kwargs):
        if isinstance(repo_or_dir, str) and repo_or_dir == "facebookresearch/dinov2":
            kwargs.setdefault("source", "local")
            return _orig_load(_hub_dir, model, *args, **kwargs)
        return _orig_load(repo_or_dir, model, *args, **kwargs)

    if getattr(_hub.load, "__smw_patched__", False):
        return
    _local_load.__smw_patched__ = True  # type: ignore[attr-defined]
    _hub.load = _local_load  # type: ignore[assignment]


_patch_torch_hub_local_dinov2()


def _patch_transformers_diffusers_shim() -> None:
    """diffusers>=0.30 内部 `from transformers.utils import FLAX_WEIGHTS_NAME` —— 该常量
    在 transformers 5.x 已删。补一个 shim 让 diffusers 能顺利 import（我们不用 flax）。
    只在真的缺失时补，保证兼容旧版 transformers。
    """
    try:
        import transformers.utils as _tu  # type: ignore
    except Exception:
        return
    for _name, _fallback in (
        ("FLAX_WEIGHTS_NAME", "flax_model.msgpack"),
        ("SAFE_WEIGHTS_NAME", "model.safetensors"),
        ("WEIGHTS_NAME", "pytorch_model.bin"),
    ):
        if not hasattr(_tu, _name):
            setattr(_tu, _name, _fallback)


_patch_transformers_diffusers_shim()


# 显式导出，方便别的模块引用路径
__all__ = ["BASE_CODE", "TRELLIS_LOCAL_DIR", "resolve_trellis_repo", "TRELLIS_TEXT_LOCAL_DIR"]
