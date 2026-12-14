# LLOD-Benchmark-Model: Low-Light Object Detection on ExDark

Thư mục tổng hợp và chuẩn hóa mã nguồn thực nghiệm lại (**reproduce**) các paper **Low-Light Object Detection** có công bố code đầy đủ và báo cáo trên tập **ExDark**, được cấu hình chạy thống nhất theo **đúng split ExDark của bạn** (`train=3,000`, `val=1,800`, `test=2,563`, 12 lớp) và giữ nguyên các thông số kỹ thuật (hyperparameters) được báo cáo trong từng paper.

---

## 1. Danh sách Paper triển khai & Paper bị bỏ qua (sau khi kiểm tra repo)

### 7 Paper hoàn chỉnh được triển khai

| # | Paper | Venue | Thư mục | Framework | Detector / Backbone | Chạy Local (Windows) | Chạy Kaggle T4x2 (2 GPU DDP) |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| 1 | **FRBNet** | NeurIPS 2025 | `1_FRBNet_NeurIPS2025/` | MMDetection 3.3 | YOLOv3 (Darknet-53) & TOOD (ResNet-50) | ✅ | ✅ |
| 2 | **YOLA** | NeurIPS 2024 | `2_YOLA_NeurIPS2024/` | MMDetection 3.3 | YOLOv3 (Darknet-53) & TOOD (ResNet-50) | ✅ | ✅ |
| 3 | **PE-YOLO** | 2023 | `3_PE_YOLO_2023/` | MMDetection 3.3 | PE_YOLOV3 (PENet + Darknet-53) | ✅ | ✅ |
| 4 | **IAT** | BMVC 2022 | `4_IAT_BMVC2022/` | MMDetection 3.3 | IAT_YOLOV3 (IAT + Darknet-53) | ✅ | ✅ |
| 5 | **YES** | CVIU 2025 | `5_YES_CVIU2025/` | PyTorch (RT-DETR) | RT-DETR-R50vd + OBE + EAM | ✅ | ✅ |
| 6 | **MASFNet** | TGRS 2025 | `6_MASFNet_TGRS2025/` | PyTorch (YOLO) | MSFNet (YOLOv4-Tiny + MASF) | ✅ | ✅ |
| 7 | **FeatEnHancer** | ICCV 2023 | `7_FeatEnHancer_ICCV2023/` | Detectron2 | Featurized Query R-CNN (ResNet-101) | ⚠️ Cần `nvcc` build Detectron2 | ✅ |

> **Lưu ý về `7_FeatEnHancer_ICCV2023`:** Mã nguồn chính thức dùng **Detectron2 + Featurized Query R-CNN** (yêu cầu biên dịch CUDA C++ extension bằng `nvcc`). Trên máy Windows hiện tại không có `nvcc` nên cấu hình mặc định chạy trên **Kaggle T4x2 / Linux** (đã viết sẵn `train_exdark_custom.py` hỗ trợ `--num-gpus 2` và kiểm tra cú pháp + COCO JSON).

### 6 Paper đã kiểm tra nhưng BỎ QUA (không đầy đủ code / không train được trực tiếp trên ExDark)

| Repo | Lý do bỏ qua |
| :--- | :--- |
| `gw-shin/SGLDet` (ICLR 2026) | Mới chỉ có `README.md` và `assets/`, chưa công bố mã nguồn. |
| `NIvykk/DENet` (ACCV 2022) | Chỉ có code test/inference (`test.py`), tác giả chưa public code training. |
| `Gatedip/GDIP-Yolo` (ICRA 2023) | Chỉ có script `infer_*.py` và `test_*.py`, không có code training. |
| `ZPDu/DAI-Net` (CVPR 2024) | `train.py` chỉ dành cho bài toán Zero-Shot Day→Night trên WIDER Face; thư mục `yolo/` chỉ là bản vá đè lên MAET cũ (PyTorch 1.6 / CUDA 10.1), không phải pipeline train trực tiếp trên ExDark. |
| `wenyyu/Image-Adaptive-YOLO` (AAAI 2022) | Dùng TensorFlow 1.14 / Python 3.6 / CUDA 10.0 cũ, không tương thích GPU Ampere và môi trường Kaggle hiện đại. |
| `cuiziteng/ICCV_MAET` (ICCV 2021) | Dùng PyTorch 1.6 / MMCV 1.1.5 / CUDA 10.1 cũ, không tương thích GPU RTX 30xx và CUDA 12.x. |

---

## 2. Thông số kỹ thuật theo Paper (Hyperparameters Summary)

| Model | Config File | Epochs / Iters | Optimizer & LR | Warmup & Scheduler | Batch Size (Paper) | Input Size | Pretrained Weights |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **FRBNet-YOLOv3** | `configs_exdark/yolov3_frbnet_exdark.py` | 24 epochs | SGD (`lr=0.001, mom=0.9, wd=5e-4, clip=35`) | LinearLR 1000 iters (0.1), MultiStep `[8, 15]` | 16 (`base_batch_size=16`) | `[320..608]` multi-scale | OpenMMLab YOLOv3 COCO (auto) |
| **FRBNet-TOOD** | `configs_exdark/tood_frbnet_exdark.py` | 24 epochs | SGD (`lr=0.001, mom=0.9, wd=5e-4, clip=35`) | LinearLR 1000 iters (0.1), MultiStep `[16, 22]` | 8 (`base_batch_size=16`) | `[320..608]` multi-scale | OpenMMLab TOOD R50 COCO (auto) |
| **YOLA-YOLOv3** | `configs_exdark/yolov3_yola_exdark.py` | 24 epochs | SGD (`lr=0.001, mom=0.9, wd=5e-4, clip=35`) | LinearLR 1000 iters (0.1), MultiStep `[18, 23]` | 4/GPU (`base_batch_size=16`) | `[320..608]` multi-scale | OpenMMLab YOLOv3 COCO (auto) |
| **YOLA-TOOD** | `configs_exdark/tood_yola_exdark.py` | 24 epochs | SGD (`lr=0.001, mom=0.9, wd=5e-4`) | LinearLR 1000 iters (0.1), MultiStep `[18, 23]` | 4/GPU (`base_batch_size=16`) | `608x608` | OpenMMLab TOOD R50 COCO (auto) |
| **PE-YOLO** | `configs_exdark/yolov3_pe_exdark.py` | 30 epochs | SGD (`lr=0.001, mom=0.9, wd=5e-4, clip=35`) | LinearLR 2000 iters (0.1), MultiStep `[18, 23]` | 8 (`base_batch_size=8`) | `[320..608]` multi-scale | OpenMMLab YOLOv3 COCO (auto) |
| **IAT-YOLOv3** | `configs_exdark/yolov3_iat_exdark.py` | 25 epochs | SGD (`lr=0.001, mom=0.9, wd=5e-4, clip=35`) | LinearLR 2000 iters (0.1), MultiStep `[18, 23]` | 8 (`base_batch_size=8`) | `[320..608]` multi-scale | `LOL_pretrain.pth` (có sẵn) + YOLOv3 COCO |
| **YES** | `configs/yes/yes_exdark_custom.yml` | 48 epochs | AdamW (`lr=1e-4, backbone=1e-5, lighter=0.02, wd=1e-4, clip=0.1, EMA=0.9999`) | MultiStep `[1000]` | 8 (4/GPU x 2 T4) | `640x640` + multi-scale `[480..800]` | `rtdetr_r50vd_6x_coco_from_paddle.pth` |
| **MASFNet** | `train_ddp.py` | 300 epochs | SGD (`lr=1e-2 -> 1e-4, mom=0.937, wd=5e-4`) | Cosine decay (`cos`), auto-scale theo `nbs=64` | 16 (8/GPU x 2 T4) | `416x416` | `yolov4_tiny_weights_coco.pth` |
| **FeatEnHancer** | `configs/exdark_custom.yaml` | 50,000 iters | AdamW (`lr=2.5e-6, wd=1e-4, clip=1.0`) | Warmup 1000 iters (`0.01`), MultiStep `[42000, 47000]` | 8 (`IMS_PER_BATCH=8`) | `[480..800]` + crop `[384, 600]` | `queryrcnn_r101_cascade_300pro_3x_f7617a4d.pth` |

---

## 3. Cài đặt 1 môi trường Conda duy nhất (`llod_bench`)

Chỉ cần **DUY NHẤT 1 môi trường Conda `llod_bench`** (Python 3.10, PyTorch 2.1.2 + CUDA 12.1, `mmcv==2.1.0`, `mmengine==0.10.5`, `mmdet==3.3.0`) để chạy toàn bộ 6/7 model trên Windows và Kaggle (riêng Kaggle có thêm tuỳ chọn `--with-detectron2` cho `FeatEnHancer`).

### Cách A: Chạy tự động bằng script (Khuyên dùng)
- **Trên Windows (PowerShell):**
  ```powershell
  cd E:\PythonFile\Project\LLOD-Benchmark-Model
  powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
  ```
- **Trên Kaggle T4x2 / Linux (tự tạo Python 3.10 venv tại `/kaggle/working/llod_env` vì Kaggle mặc định dùng Python 3.13):**
  ```bash
  bash setup_kaggle.sh                    # Cho 6 model (FRBNet, YOLA, PE-YOLO, IAT, YES, MASFNet)
  bash setup_kaggle.sh --with-detectron2  # Nếu chạy thêm FeatEnHancer (cài thêm Detectron2)
  # Sau đó gọi Python bằng: /kaggle/working/llod_env/bin/python (hoặc source /kaggle/working/llod_env/bin/activate)
  ```

### Cách B: Cài đặt thủ công từng bước (Windows / Linux)
```bash
# 1. Tạo môi trường Python 3.10
conda create -n llod_bench python=3.10 -y
conda activate llod_bench

# 2. Cài PyTorch 2.1.2 + CUDA 12.1 (tương thích wheel prebuilt của mmcv 2.1.0)
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121

# 3. Ghim setuptools<70 trước khi cài MMCV
pip install "setuptools<70" wheel

# 4. Cài prebuilt mmcv 2.1.0 (không cần biên dịch C++) và mmengine
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
pip install mmengine==0.10.5

# 5. Cài các thư viện dùng chung (giữ opencv<4.11, onnx==1.15.0, ml-dtypes<0.5 để không kéo NumPy 2.x)
pip install pycocotools "opencv-python<4.11" Pillow PyYAML scipy tqdm timm einops matplotlib scikit-image tensorboard terminaltables shapely "onnx==1.15.0" "onnxruntime==1.17.3" "ml-dtypes<0.5" gdown

# 6. Cài đặt shared_mmdetection (v3.3.0) ở chế độ editable
pip install --no-deps --no-build-isolation -e ./shared_mmdetection

# 7. Ghim chắc chắn numpy==1.26.4 ở bước cuối cùng (tránh NumPy 2.x làm lỗi mmcv/mmdet)
pip install "numpy==1.26.4"

# (Tuỳ chọn trên Linux/Kaggle nếu chạy 7_FeatEnHancer_ICCV2023)
pip install 'git+https://github.com/facebookresearch/detectron2.git' --no-build-isolation
```

Kiểm tra nhanh môi trường:
```bash
python -c "import torch, mmcv, mmengine, mmdet, cv2, numpy; from mmcv.ops import DeformConv2dPack; print('OK:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'np:', numpy.__version__, 'mmcv:', mmcv.__version__, 'mmdet:', mmdet.__version__)"
```

---

## 4. Chuẩn bị dữ liệu ExDark (theo đúng split của bạn, không copy ảnh)

Script `datasets/prepare_exdark.py` đọc trực tiếp từ `E:\PythonFile\Project\Low-Light-Object-Detection\dataset\ExDark` (`train=3,000`, `val=1,800`, `test=2,563`) và xuất đồng thời 3 định dạng annotation (`voc/`, `coco/`, `masfnet/`) vào `datasets/ExDark_prepared` (đa luồng `--workers 16`, có thanh tiến độ `tqdm` và tuỳ chọn `--formats voc,coco,masfnet`):

```bash
conda activate llod_bench
python datasets/prepare_exdark.py \
  --src "E:/PythonFile/Project/Low-Light-Object-Detection/dataset/ExDark" \
  --dst "E:/PythonFile/Project/LLOD-Benchmark-Model/datasets/ExDark_prepared" \
  --workers 16
```

---

## 5. Lệnh Training & Evaluation cho từng Model

> **Lưu ý trên máy Local (RTX 3050 4GB VRAM):** Thêm `--batch-size 2` (hoặc `4`) và `--amp` (hoặc `--fp16` với MASFNet) nếu bị tràn VRAM 4GB. Khi chạy trên **Kaggle T4x2 (15GB VRAM x 2 GPU)** có thể giữ nguyên batch size chuẩn của paper.
> **Tự động Test sau khi Train (`--auto-test`):** Tất cả 7 launcher (`train_ddp.py` và `train_exdark_custom.py`) đều hỗ trợ thêm cờ `--auto-test` để tự động chấm điểm trên tập **`test` (2,563 ảnh)** ngay sau khi train xong mà không cần gõ lệnh test riêng.

### 1) FRBNet (NeurIPS 2025) — `1_FRBNet_NeurIPS2025`
- **Local 1-GPU:**
  ```bash
  cd 1_FRBNet_NeurIPS2025
  python train_ddp.py --config yolov3 --gpus 1 --batch-size 4 --amp
  python train_ddp.py --config tood   --gpus 1 --batch-size 2 --amp
  ```
- **Kaggle T4x2 (2-GPU DDP):**
  ```bash
  python 1_FRBNet_NeurIPS2025/train_ddp.py --config yolov3 --gpus 2 --batch-size 8 --auto-scale-lr --img-root /kaggle/input/exdark/images --ann-root /kaggle/working/ExDark_prepared/voc --work-dir /kaggle/working/work_dirs/frbnet_yolov3
  python 1_FRBNet_NeurIPS2025/train_ddp.py --config tood   --gpus 2 --batch-size 4 --auto-scale-lr --img-root /kaggle/input/exdark/images --ann-root /kaggle/working/ExDark_prepared/voc --work-dir /kaggle/working/work_dirs/frbnet_tood
  ```
- **Test trên tập test (2,563 ảnh) chuẩn hóa (`eval.py` + `measure.py`):**
  ```bash
  python 1_FRBNet_NeurIPS2025/eval.py --weights results/1/best_pascal_voc_mAP_epoch_24.pth --split test --save_compare True --vis_max 20
  # Hoặc gọi qua launcher:
  python 1_FRBNet_NeurIPS2025/train_ddp.py --config yolov3 --test-only results/1/best_pascal_voc_mAP_epoch_24.pth
  ```

### 2) YOLA (NeurIPS 2024) — `2_YOLA_NeurIPS2024`
- **Local 1-GPU:**
  ```bash
  cd 2_YOLA_NeurIPS2024
  python train_ddp.py --config yolov3 --gpus 1 --batch-size 4 --amp
  python train_ddp.py --config tood   --gpus 1 --batch-size 2 --amp
  ```
- **Kaggle T4x2 (2-GPU DDP):**
  ```bash
  python 2_YOLA_NeurIPS2024/train_ddp.py --config yolov3 --gpus 2 --batch-size 8 --auto-scale-lr --img-root /kaggle/input/exdark/images --ann-root /kaggle/working/ExDark_prepared/voc --work-dir /kaggle/working/work_dirs/yola_yolov3
  python 2_YOLA_NeurIPS2024/train_ddp.py --config tood   --gpus 2 --batch-size 4 --auto-scale-lr --img-root /kaggle/input/exdark/images --ann-root /kaggle/working/ExDark_prepared/voc --work-dir /kaggle/working/work_dirs/yola_tood
  ```
- **Test trên tập test (`eval.py`):**
  ```bash
  python 2_YOLA_NeurIPS2024/eval.py --weights work_dirs/tood_yola_exdark/best_pascal_voc_mAP_epoch_XX.pth --split test
  ```

### 3) PE-YOLO (2023) — `3_PE_YOLO_2023`
- **Local 1-GPU:**
  ```bash
  cd 3_PE_YOLO_2023
  python train_ddp.py --gpus 1 --batch-size 4 --amp
  ```
- **Kaggle T4x2 (2-GPU DDP, tổng batch = 4 x 2 = 8 chuẩn paper):**
  ```bash
  python 3_PE_YOLO_2023/train_ddp.py --gpus 2 --batch-size 4 --img-root /kaggle/input/exdark/images --ann-root /kaggle/working/ExDark_prepared/voc --work-dir /kaggle/working/work_dirs/pe_yolo
  ```
- **Test trên tập test (`eval.py`):**
  ```bash
  python 3_PE_YOLO_2023/eval.py --weights work_dirs/yolov3_pe_exdark/best_pascal_voc_mAP_epoch_XX.pth --split test
  ```

### 4) IAT-YOLOv3 (BMVC 2022) — `4_IAT_BMVC2022`
- **Local 1-GPU:**
  ```bash
  cd 4_IAT_BMVC2022
  python train_ddp.py --gpus 1 --batch-size 4 --amp
  ```
- **Kaggle T4x2 (2-GPU DDP, tổng batch = 4 x 2 = 8 chuẩn paper):**
  ```bash
  python 4_IAT_BMVC2022/train_ddp.py --gpus 2 --batch-size 4 --img-root /kaggle/input/exdark/images --ann-root /kaggle/working/ExDark_prepared/voc --work-dir /kaggle/working/work_dirs/iat_yolo
  ```
- **Test trên tập test (`eval.py`):**
  ```bash
  python 4_IAT_BMVC2022/eval.py --weights work_dirs/yolov3_iat_exdark/best_pascal_voc_mAP_epoch_XX.pth --split test
  ```

### 5) YES (CVIU 2025) — `5_YES_CVIU2025`
- Pretrained COCO weight (khuyên dùng để đạt kết quả chuẩn paper): tải `rtdetr_r50vd_6x_coco_from_paddle.pth`.
- **Local 1-GPU:**
  ```bash
  cd 5_YES_CVIU2025
  python train_ddp.py --gpus 1 --batch-size 2 --amp --tuning rtdetr_r50vd_6x_coco_from_paddle.pth
  ```
- **Kaggle T4x2 (2-GPU DDP, tổng batch = 4 x 2 = 8 chuẩn paper):**
  ```bash
  python 5_YES_CVIU2025/train_ddp.py --gpus 2 --batch-size 4 --tuning rtdetr_r50vd_6x_coco_from_paddle.pth --img-root /kaggle/input/exdark/images --ann-root /kaggle/working/ExDark_prepared/coco/annotations --output-dir /kaggle/working/work_dirs/yes_exdark
  ```
- **Test trên tập test (`eval.py`):**
  ```bash
  python 5_YES_CVIU2025/eval.py --weights work_dirs/yes_exdark/best.pth --split test
  ```

### 6) MASFNet (TGRS 2025) — `6_MASFNet_TGRS2025`
- Pretrained COCO weight: `yolov4_tiny_weights_coco.pth` (từ `gdown 1Y2M-nUEL_cHnQeLzgJO_sFBKTegUUAPq`).
- **Local 1-GPU:**
  ```bash
  cd 6_MASFNet_TGRS2025
  python train_ddp.py --batch-size 8 --fp16 --model-path model_data/yolov4_tiny_weights_coco.pth
  ```
- **Kaggle T4x2 (2-GPU DDP, tổng batch = 16 = 8/GPU chuẩn paper):**
  ```bash
  /kaggle/working/llod_env/bin/python -m torch.distributed.run --nproc_per_node=2 6_MASFNet_TGRS2025/train_ddp.py \
    --batch-size 16 --fp16 \
    --train-ann /kaggle/working/ExDark_prepared/masfnet/train.txt \
    --val-ann   /kaggle/working/ExDark_prepared/masfnet/val.txt \
    --classes-path /kaggle/working/ExDark_prepared/masfnet/exdark_classes.txt \
    --model-path /kaggle/working/weights/yolov4_tiny_weights_coco.pth \
    --save-dir /kaggle/working/work_dirs/masfnet_exdark
  ```
- **Eval trên tập test (`eval.py`):**
  ```bash
  python 6_MASFNet_TGRS2025/eval.py --weights work_dirs/masfnet_exdark/best_epoch_weights.pth --split test
  ```

### 7) FeatEnHancer (ICCV 2023) — `7_FeatEnHancer_ICCV2023` (Kaggle T4x2 / Linux)
- **Kaggle T4x2 (2-GPU DDP, chuẩn paper `IMS_PER_BATCH=8`):**
  ```bash
  cd 7_FeatEnHancer_ICCV2023/low-light-object-detection-detectron2
  python train_exdark_custom.py \
    --config-file configs/exdark_custom.yaml \
    --num-gpus 2 \
    --img-root /kaggle/input/exdark/images \
    --ann-root /kaggle/working/ExDark_prepared/coco/annotations \
    OUTPUT_DIR /kaggle/working/work_dirs/featenhancer_exdark \
    MODEL.WEIGHTS /kaggle/working/weights/queryrcnn_r101_cascade_300pro_3x_f7617a4d.pth
  ```
- **Test trên tập test (`eval.py` hoặc `train_exdark_custom.py`):**
  ```bash
  python 7_FeatEnHancer_ICCV2023/eval.py --weights /kaggle/working/work_dirs/featenhancer_exdark/model_final.pth --img_root /kaggle/input/exdark/images --ann_root /kaggle/working/ExDark_prepared/coco/annotations --split test
  ```
  - **Chấm điểm lại từ thư mục `.txt` đã xuất (`measure.py`):**
  ```bash
  python measure.py --exdark --split test --pred_dir results/eval/frbnet_yolov3/exdark_test/preds --method coco
  ```

---

## 6. Hướng dẫn Kaggle T4x2 chi tiết

Xem file [KAGGLE_T4x2_GUIDE.md](KAGGLE_T4x2_GUIDE.md) để copy-paste trực tiếp các cell chạy trên Kaggle Notebook (`GPU T4 x2`).
