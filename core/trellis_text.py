"""Load TRELLIS text-to-3D pipeline (CLIP cond, txt flow models).

MorphAny3D only ships TrellisImageTo3DPipeline; text weights live in
``microsoft/TRELLIS-text-large`` with decoders borrowed from image-large.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

from . import _env  # noqa: F401

TRELLIS_TEXT_LOCAL_DIR = "/root/gpufree-data/models/TRELLIS-text-large"
TRELLIS_IMAGE_LOCAL_DIR = _env.TRELLIS_LOCAL_DIR
CLIP_LOCAL_DIR = "/root/gpufree-data/models/clip-vit-large-patch14"

_TEXT_CKPTS = (
    "ss_flow_txt_dit_L_16l8_fp16.safetensors",
    "slat_flow_txt_dit_L_64l8p2_fp16.safetensors",
)

_IMAGE_DECODER_STEMS = (
    "ss_dec_conv3d_16l8_fp16",
    "slat_dec_gs_swin8_B_64l8gs32_fp16",
    "slat_dec_rf_swin8_B_64l8r16_fp16",
    "slat_dec_mesh_swin8_B_64l8m256c_fp16",
)

_TEXT_FLOW_STEMS = (
    "ss_flow_txt_dit_L_16l8_fp16",
    "slat_flow_txt_dit_L_64l8p2_fp16",
)


def _trellis_repo_root() -> str:
    return os.path.join(_env.BASE_CODE, "TRELLIS")


def text_weights_ready() -> bool:
    ck = os.path.join(TRELLIS_TEXT_LOCAL_DIR, "ckpts")
    for stem in ("ss_flow_txt_dit_L_16l8_fp16", "slat_flow_txt_dit_L_64l8p2_fp16"):
        if not os.path.isfile(os.path.join(ck, f"{stem}.safetensors")):
            return False
        if not os.path.isfile(os.path.join(ck, f"{stem}.json")):
            return False
    return True


def ensure_local_text_pipeline_json() -> str:
    """Write pipeline.json with local absolute ckpt paths (decoders from image-large)."""
    os.makedirs(os.path.join(TRELLIS_TEXT_LOCAL_DIR, "ckpts"), exist_ok=True)
    img_ck = os.path.join(TRELLIS_IMAGE_LOCAL_DIR, "ckpts")
    txt_ck = os.path.join(TRELLIS_TEXT_LOCAL_DIR, "ckpts")
    for stem in _IMAGE_DECODER_STEMS:
        if not os.path.isfile(os.path.join(img_ck, f"{stem}.safetensors")):
            raise FileNotFoundError(f"missing image decoder: {img_ck}/{stem}.safetensors")
    for stem in _TEXT_FLOW_STEMS:
        for ext in (".safetensors", ".json"):
            if not os.path.isfile(os.path.join(txt_ck, f"{stem}{ext}")):
                raise FileNotFoundError(f"missing text flow ckpt: {txt_ck}/{stem}{ext}")

    src = os.path.join(TRELLIS_TEXT_LOCAL_DIR, "pipeline.json")
    if os.path.isfile(src):
        with open(src) as f:
            base = json.load(f)
    else:
        raise FileNotFoundError(f"missing {src}")

    args = base["args"]
    clip_model = args.get("text_cond_model", "openai/clip-vit-large-patch14")
    if os.path.isfile(os.path.join(CLIP_LOCAL_DIR, "model.safetensors")):
        clip_model = CLIP_LOCAL_DIR
    args["text_cond_model"] = clip_model
    args["models"] = {
        "sparse_structure_decoder": os.path.join(img_ck, "ss_dec_conv3d_16l8_fp16"),
        "sparse_structure_flow_model": os.path.join(txt_ck, "ss_flow_txt_dit_L_16l8_fp16"),
        "slat_decoder_gs": os.path.join(img_ck, "slat_dec_gs_swin8_B_64l8gs32_fp16"),
        "slat_decoder_rf": os.path.join(img_ck, "slat_dec_rf_swin8_B_64l8r16_fp16"),
        "slat_decoder_mesh": os.path.join(img_ck, "slat_dec_mesh_swin8_B_64l8m256c_fp16"),
        "slat_flow_model": os.path.join(txt_ck, "slat_flow_txt_dit_L_64l8p2_fp16"),
    }
    out = os.path.join(TRELLIS_TEXT_LOCAL_DIR, "pipeline.local.json")
    with open(out, "w") as f:
        json.dump({"name": "TrellisTextTo3DPipeline", "args": args}, f, indent=2)
    return out


def resolve_trellis_text_repo() -> str:
    if not text_weights_ready():
        raise RuntimeError(
            f"TRELLIS-text-large weights incomplete under {TRELLIS_TEXT_LOCAL_DIR}/ckpts. "
            f"Need: {_TEXT_CKPTS}"
        )
    ensure_local_text_pipeline_json()
    return TRELLIS_TEXT_LOCAL_DIR


def _import_text_pipeline_class():
    from trellis.pipelines.trellis_text_to_3d import TrellisTextTo3DPipeline

    return TrellisTextTo3DPipeline


def load_trellis_text_pipeline() -> Any:
    """Load TrellisTextTo3DPipeline from local hybrid checkpoint layout."""
    resolve_trellis_text_repo()
    # Patch pipeline.json in-place for from_pretrained(local_dir)
    local_json = ensure_local_text_pipeline_json()
    pipe_dir = TRELLIS_TEXT_LOCAL_DIR
    target = os.path.join(pipe_dir, "pipeline.json")
    if os.path.realpath(local_json) != os.path.realpath(target):
        with open(local_json) as f:
            data = json.load(f)
        with open(target, "w") as f:
            json.dump(data, f, indent=2)

    # CLIP via hf-mirror; disable xet CDN (often times out here)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    cls = _import_text_pipeline_class()
    pipeline = cls.from_pretrained(pipe_dir)
    pipeline.cuda()
    return pipeline
