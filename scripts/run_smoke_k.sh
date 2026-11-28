#!/bin/bash
set -e
source /opt/conda/etc/profile.d/conda.sh
conda activate smw
export ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers SPCONV_ALGO=native
cd /root/gpufree-data/StyleMorphWorld
exec python -m scripts.smoke_k_target
