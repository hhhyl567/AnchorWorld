#!/bin/bash
# Run 3x3_five_anchors: 5 image anchors (4 corners + center) with softmax_rbf weights.
# Interior edge-mid tiles get K=5 activated anchors — validates K>=5 sampler path.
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
    --config configs/3x3_five_anchors.json \
    --out outputs/3x3_five_anchors
