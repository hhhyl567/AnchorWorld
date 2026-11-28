#!/bin/bash
# Run 3x3_four_corners: 2 image anchors + 2 prompt anchors at four corners.
# The prompt anchors go through core.anchor_generator with SMW_ANCHOR_STUB=1 —
# no FLUX weights required, image is a deterministic label-colored gradient.
# Enable via `SMW_ANCHOR_STUB=0 hf auth login && huggingface-cli download ...`
# to swap to the real FLUX path.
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

# P3 stub: prompt-based anchors use a deterministic label-color image instead
# of downloading FLUX.1-dev (~24GB). Set SMW_ANCHOR_STUB=0 once the weights are
# in $HF_HOME to switch to real FLUX.
export SMW_ANCHOR_STUB=${SMW_ANCHOR_STUB:-1}

cd /root/gpufree-data/StyleMorphWorld
exec python -m pipeline.build_world \
    --config configs/3x3_four_corners.json \
    --out outputs/3x3_four_corners
