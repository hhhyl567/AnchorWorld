#!/bin/bash
set -e
source /opt/conda/etc/profile.d/conda.sh
conda activate smw
cd /root/gpufree-data/StyleMorphWorld
exec python -m pipeline.build_world --config configs/morph_1x3.json --out outputs/morph_1x3
