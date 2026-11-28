#!/bin/bash
# Run 3x3_prompt_heavy: 3 prompt-based anchors + 1 image anchor, all sharing
# the same control_reference. Build18 stub is depth-aware so the four anchors
# share a silhouette — good stress test for the K=4 morph tile in the center.
set -e
source /opt/conda/etc/profile.d/conda.sh
conda activate smw

export HF_HOME=${HF_HOME:-/root/gpufree-data/caches/huggingface}
export TORCH_HOME=${TORCH_HOME:-/root/gpufree-data/caches/torch}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-/root/gpufree-data/caches/pip}
export TMPDIR=${TMPDIR:-/root/gpufree-data/tmp}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/root/gpufree-data/tmp/torch_ext}

export CUDA_HOME=${CUDA_HOME:-/root/gpufree-data/opt/cuda-11.8}
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}

export ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers SPCONV_ALGO=native

# Depth-aware stub: no FLUX weights needed. Setting to 0 requires
# `hf auth login && huggingface-cli download black-forest-labs/FLUX.1-dev`.
export SMW_ANCHOR_STUB=${SMW_ANCHOR_STUB:-1}

cd /root/gpufree-data/StyleMorphWorld
exec python -m pipeline.build_world \
    --config configs/3x3_prompt_heavy.json \
    --out outputs/3x3_prompt_heavy
