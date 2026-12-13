#!/usr/bin/env bash
# ==============================================================================
# LLOD-Benchmark: Unified Environment Setup for Kaggle T4x2 / Linux
# Usage:
#   bash setup_kaggle.sh                  # Installs deps for FRBNet, YOLA, PE-YOLO, IAT, YES, MASFNet
#   bash setup_kaggle.sh --with-detectron2 # Also compiles Detectron2 for FeatEnHancer (7th paper)
# ==============================================================================
set -e

WITH_D2=false
for arg in "$@"; do
  if [[ "$arg" == "--with-detectron2" ]]; then
    WITH_D2=true
  fi
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[1/5] Installing PyTorch 2.1.2 + CUDA 12.1..."
pip install -q torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121

echo "[2/5] Pinning numpy==1.26.4 and setuptools<70..."
pip install -q "numpy==1.26.4" "setuptools<70" wheel

echo "[3/5] Installing prebuilt mmcv==2.1.0 & mmengine==0.10.5..."
pip install -q mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
pip install -q mmengine==0.10.5

echo "[4/5] Installing common dependencies..."
pip install -q pycocotools "opencv-python<4.11" Pillow PyYAML scipy tqdm timm einops matplotlib scikit-image tensorboard terminaltables shapely "onnx==1.15.0" "onnxruntime==1.17.3" "ml-dtypes<0.5" gdown

echo "[5/5] Installing shared_mmdetection (v3.3.0)..."
MMDET_DIR="${SCRIPT_DIR}/shared_mmdetection"
if [[ ! -d "${MMDET_DIR}/.git" ]]; then
  git clone --depth 1 --branch v3.3.0 https://github.com/open-mmlab/mmdetection.git "${MMDET_DIR}"
fi
pip install -q --no-deps --no-build-isolation -e "${MMDET_DIR}"

echo "[Pin] Ensuring numpy==1.26.4 for MMCV/MMDet compatibility..."
pip install -q "numpy==1.26.4"

if [[ "$WITH_D2" == true ]]; then
  echo "[Bonus] Installing Detectron2 for FeatEnHancer (requires nvcc)..."
  pip install -q 'git+https://github.com/facebookresearch/detectron2.git' --no-build-isolation
fi

python -c "import torch, torchvision, mmcv, mmengine, mmdet, pycocotools, cv2; from mmcv.ops import DeformConv2dPack; print('OK:', torch.__version__, 'GPUs:', torch.cuda.device_count(), 'mmcv:', mmcv.__version__, 'mmdet:', mmdet.__version__)"
