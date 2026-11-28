#!/bin/bash
set -e
source /opt/conda/etc/profile.d/conda.sh
conda activate smw
cd /root/gpufree-data/StyleMorphWorld
exec python -m pipeline.build_world --config configs/one_tile.json --out outputs/one_tile
