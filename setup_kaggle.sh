#!/usr/bin/env bash
# ==============================================================================
# LLOD-Benchmark-Model: Unified Environment Setup for Kaggle T4x2 / Linux
# Bootstraps an isolated Python 3.10 venv (/kaggle/working/llod_env) via uv
# because Kaggle's system Python is 3.13 (no PyTorch 2.1.2 / mmcv 2.1.0 wheels).
#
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
VENV_DIR="${LLOD_VENV_DIR:-/kaggle/working/llod_env}"
export UV_LINK_MODE=copy

echo "[1/7] Bootstrapping Python 3.10 venv at ${VENV_DIR} using uv..."
if ! command -v uv >/dev/null 2>&1; then
  pip install -q uv
fi
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  uv venv --python 3.10 --seed "${VENV_DIR}"
fi

PY="${VENV_DIR}/bin/python"
PIP="${VENV_DIR}/bin/pip"

echo "[2/7] Installing PyTorch 2.1.2 + CUDA 12.1 into Python 3.10 venv..."
uv pip install --python "${PY}" torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121

echo "[3/7] Pinning setuptools<70, wheel, and numpy==1.26.4..."
uv pip install --python "${PY}" "setuptools<70" wheel "numpy==1.26.4"

echo "[4/7] Installing prebuilt mmcv==2.1.0 (cu121/torch2.1) & mmengine==0.10.5..."
"${PIP}" install -q mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
uv pip install --python "${PY}" mmengine==0.10.5

echo "[5/7] Installing shared dependencies..."
uv pip install --python "${PY}" pycocotools "opencv-python<4.11" Pillow PyYAML scipy tqdm timm einops matplotlib scikit-image tensorboard terminaltables shapely "onnx==1.15.0" "onnxruntime==1.17.3" "ml-dtypes<0.5" gdown

echo "[6/7] Installing shared_mmdetection (v3.3.0)..."
MMDET_DIR="${SCRIPT_DIR}/shared_mmdetection"
if [[ ! -f "${MMDET_DIR}/setup.py" ]]; then
  rm -rf "${MMDET_DIR}"
  git clone --depth 1 --branch v3.3.0 https://github.com/open-mmlab/mmdetection.git "${MMDET_DIR}"
fi
"${PIP}" install -q --no-deps --no-build-isolation -e "${MMDET_DIR}"

echo "[7/7] Final numpy==1.26.4 pin for MMCV/MMDet compatibility..."
"${PIP}" install -q "numpy==1.26.4"

if [[ "$WITH_D2" == true ]]; then
  echo "[Bonus] Installing Detectron2 for FeatEnHancer (targeting Kaggle T4 sm_75)..."
  TORCH_CUDA_ARCH_LIST="7.5" "${PIP}" install -q 'git+https://github.com/facebookresearch/detectron2.git' --no-build-isolation
fi

"${PY}" -c "import sys, torch, torchvision, mmcv, mmengine, mmdet, pycocotools, cv2, numpy, shapely; from mmcv.ops import DeformConv2dPack; print('OK Python:', sys.version.split()[0], 'Torch:', torch.__version__, 'GPUs:', torch.cuda.device_count(), 'np:', numpy.__version__, 'mmcv:', mmcv.__version__, 'mmdet:', mmdet.__version__)"

echo ""
echo "========================================================================"
echo "Setup complete! Use '${PY}' (or run 'source ${VENV_DIR}/bin/activate')"
echo "before running prepare_exdark.py or train_ddp.py in Kaggle cells."
echo "========================================================================"
