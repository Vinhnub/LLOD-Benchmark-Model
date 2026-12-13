# ==============================================================================
# LLOD-Benchmark: Unified Conda Environment Setup Script (Windows PowerShell)
# Supports 6/7 papers locally on Windows (FRBNet, YOLA, PE-YOLO, IAT, YES, MASFNet)
# (FeatEnHancer requires Linux/Kaggle T4x2 with nvcc to compile Detectron2)
# ==============================================================================
$ErrorActionPreference = "Stop"

Write-Host "[1/6] Creating conda environment 'llod_bench' (Python 3.10)..." -ForegroundColor Cyan
conda create -n llod_bench python=3.10 -y

$PY = "$env:USERPROFILE\anaconda3\envs\llod_bench\python.exe"
if (-not (Test-Path $PY)) {
    $condaBase = (conda info --base).Trim()
    $PY = Join-Path $condaBase "envs\llod_bench\python.exe"
}
if (-not (Test-Path $PY)) {
    throw "Could not locate python.exe in llod_bench environment!"
}

Write-Host "[2/6] Installing PyTorch 2.1.2 + CUDA 12.1..." -ForegroundColor Cyan
& $PY -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121

Write-Host "[3/6] Pinning numpy==1.26.4 and setuptools<70..." -ForegroundColor Cyan
& $PY -m pip install "numpy==1.26.4" "setuptools<70" wheel

Write-Host "[4/6] Installing prebuilt mmcv==2.1.0 (cu121/torch2.1) & mmengine==0.10.5..." -ForegroundColor Cyan
& $PY -m pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
& $PY -m pip install mmengine==0.10.5

Write-Host "[5/6] Installing shared dependencies..." -ForegroundColor Cyan
& $PY -m pip install pycocotools "opencv-python<4.11" Pillow PyYAML scipy tqdm timm einops matplotlib scikit-image tensorboard terminaltables shapely "onnx==1.15.0" "onnxruntime==1.17.3" "ml-dtypes<0.5" gdown

Write-Host "[6/6] Cloning & installing shared_mmdetection (v3.3.0)..." -ForegroundColor Cyan
$ROOT = Split-Path -Parent $MyInvocation.MyCommand.Path
$MMDET_DIR = Join-Path $ROOT "shared_mmdetection"
if (-not (Test-Path (Join-Path $MMDET_DIR "setup.py"))) {
    if (Test-Path $MMDET_DIR) { Remove-Item -Recurse -Force $MMDET_DIR }
    git clone --depth 1 --branch v3.3.0 https://github.com/open-mmlab/mmdetection.git $MMDET_DIR
}
& $PY -m pip install --no-deps --no-build-isolation -e $MMDET_DIR

Write-Host "[Pin] Ensuring numpy==1.26.4 for MMCV/MMDet compatibility..." -ForegroundColor Cyan
& $PY -m pip install "numpy==1.26.4"

Write-Host "Verifying installation..." -ForegroundColor Green
& $PY -c "import torch, torchvision, mmcv, mmengine, mmdet, pycocotools, cv2; from mmcv.ops import DeformConv2dPack; print('OK:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'mmcv:', mmcv.__version__, 'mmdet:', mmdet.__version__)"
