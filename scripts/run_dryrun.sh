#!/bin/bash
# Run the FULL dryrun with real renderer (nvdiffrast + diff_gaussian_rasterization
# installed in Build6). Falls back to no_renderer version if $NO_RENDERER=1.
set -e
source /opt/conda/etc/profile.d/conda.sh
conda activate smw

# Cache/tmp on big disk (Build5 layout)
export HF_HOME=${HF_HOME:-/root/gpufree-data/caches/huggingface}
export TORCH_HOME=${TORCH_HOME:-/root/gpufree-data/caches/torch}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-/root/gpufree-data/caches/pip}
export TMPDIR=${TMPDIR:-/root/gpufree-data/tmp}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/root/gpufree-data/tmp/torch_ext}

# CUDA 11.8 runtime libs (cublas etc.) — needed to load diff_gaussian_rasterization._C
# and nvdiffrast._nvdiffrast_c at import time.
export CUDA_HOME=${CUDA_HOME:-/root/gpufree-data/opt/cuda-11.8}
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}

export ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers SPCONV_ALGO=native

cd /root/gpufree-data/StyleMorphWorld
if [ "${NO_RENDERER:-0}" = "1" ]; then
  exec python -m scripts.dryrun_dual_target_no_renderer
else
  exec python -m scripts.dryrun_dual_target
fi
