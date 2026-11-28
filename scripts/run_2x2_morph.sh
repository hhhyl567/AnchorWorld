#!/bin/bash
set -e
source /opt/conda/etc/profile.d/conda.sh
conda activate smw
cd /root/gpufree-data/StyleMorphWorld
exec python -m pipeline.build_world --config configs/2x2_morph.json --out outputs/2x2_morph
