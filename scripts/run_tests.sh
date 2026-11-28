#!/bin/bash
set -e
source /opt/conda/etc/profile.d/conda.sh
conda activate smw
cd /root/gpufree-data/StyleMorphWorld
exec python -m pytest tests/ -x -q
