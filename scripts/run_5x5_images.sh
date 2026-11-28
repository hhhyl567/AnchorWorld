#!/bin/bash
# Run 5x5_images_only: 4 image anchors at corners + 21 K-cond morph tiles (12 K=2 + 9 K=4).
# Sanity extension of the 3x3 real run; validates K-cond scaling to 25 tiles.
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

cd /root/gpufree-data/StyleMorphWorld
exec python -m pipeline.build_world \
    --config configs/5x5_images_only.json \
    --out outputs/5x5_images
