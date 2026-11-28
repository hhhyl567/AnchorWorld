#!/usr/bin/env bash
# StyleMorphWorld 环境搭建脚本。
#
# 使用：
#   bash setup_env.sh          # 全装（含 FLUX + ControlNet + Blender）
#   bash setup_env.sh --minimal # 只装核心（跳过 FLUX/Blender，仅 image 类 anchor 可用）
#
# 依赖 MorphAny3D 的 setup.sh：本脚本前置调用它，然后叠加 SynCity 轻依赖 + ControlNet。
#
# 前置：
#   - Ubuntu 20.04 / 22.04
#   - CUDA 11.8 已装
#   - conda 已装（会创建/激活 env `smw`）

set -e

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Auto-detect upstream repos dir (naming has been Code_base or Base_code).
if [[ -d "${HERE}/../Code_base" ]]; then
    BASE_CODE="$(cd "${HERE}/../Code_base" && pwd)"
elif [[ -d "${HERE}/../Base_code" ]]; then
    BASE_CODE="$(cd "${HERE}/../Base_code" && pwd)"
else
    echo "[setup] ERROR: 找不到 Code_base 或 Base_code 目录" >&2
    exit 1
fi

MODE="full"
if [[ "$1" == "--minimal" ]]; then
    MODE="minimal"
fi

echo "[setup] mode=${MODE}"
echo "[setup] BASE_CODE=${BASE_CODE}"

# ---------- 1. MorphAny3D 主环境 ----------
if ! conda env list | grep -q "^smw "; then
    echo "[setup] creating conda env smw (python 3.10)"
    conda create -n smw python=3.10 -y
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate smw

cd "${BASE_CODE}/MorphAny3D"
if [[ ! -f "setup.sh" ]]; then
    echo "[setup] ERROR: MorphAny3D/setup.sh 找不到" >&2
    exit 1
fi

# MorphAny3D 需要 torch 2.4 + CUDA 11.8 + spconv + flash-attn + xformers + kaolin
bash ./setup.sh --basic --xformers --flash-attn --diffoctreerast --spconv --mipgaussian --kaolin --nvdiffrast

# PyTorch3D（MorphAny3D 依赖）
conda install -y https://anaconda.org/pytorch3d/pytorch3d/0.7.8/download/linux-64/pytorch3d-0.7.8-py310_cu118_pyt240.tar.bz2 || true

# ---------- 2. SynCity 轻依赖 ----------
pip install fire "imageio[ffmpeg]" opencv-python scipy trimesh open3d plyfile tqdm dill

# ---------- 3. StyleMorphWorld 附加依赖 ----------
pip install gradio numpy Pillow

# ---------- 4. FLUX + ControlNet（--full 才装） ----------
if [[ "${MODE}" == "full" ]]; then
    echo "[setup] installing FLUX + ControlNet-Depth"
    pip install "diffusers>=0.30" transformers accelerate sentencepiece protobuf

    # 抽 depth 用 depth-anything（若 ControlNet annotator 装不上）
    pip install depth-anything || true

    # SynCity FLUX inpainting server 依赖
    cd "${BASE_CODE}/syncity"
    if [[ -f "./inpainting_server.sh" ]]; then
        ./inpainting_server.sh --install || echo "[setup] FLUX server 安装失败，continue"
    fi

    # Blender 3.6.19
    BLENDER_DIR="${BASE_CODE}/syncity/blender-3.6.19-linux-x64"
    if [[ ! -d "${BLENDER_DIR}" ]]; then
        echo "[setup] downloading Blender 3.6.19 ..."
        cd "${BASE_CODE}/syncity"
        wget -q https://download.blender.org/release/Blender3.6/blender-3.6.19-linux-x64.tar.xz
        tar -xf blender-3.6.19-linux-x64.tar.xz
        rm blender-3.6.19-linux-x64.tar.xz
    fi
fi

# ---------- 5. 验证 ----------
cd "${HERE}"
python -c "
import sys
sys.path.insert(0, '${BASE_CODE}/MorphAny3D')
import trellis
print('[verify] trellis at:', trellis.__file__)
"

echo "[setup] done. Activate with: conda activate smw"
