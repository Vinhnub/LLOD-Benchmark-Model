# Hướng dẫn Train tất cả các Model trên Kaggle `GPU T4 x2` (2-GPU DDP)

Hướng dẫn từng cell để copy-paste trực tiếp vào Kaggle Notebook (bật **Settings -> Accelerator -> GPU T4 x2** và **Internet -> On**).

> **Quan trọng:** Kaggle mặc định dùng **Python 3.13**, không có wheel cho `torch==2.1.2` và `mmcv==2.1.0`. Script `setup_kaggle.sh` sẽ tự tạo 1 môi trường **Python 3.10 venv** riêng tại `/kaggle/working/llod_env` bằng `uv`. Các cell chạy code bên dưới đều gọi qua `/kaggle/working/llod_env/bin/python` (hoặc `source /kaggle/working/llod_env/bin/activate`). Toàn bộ script đã tự set `MPLBACKEND=Agg` để tránh xung đột với Jupyter inline backend của Kaggle.

---

## Cell 1: Kiểm tra 2 GPU T4 & Đường dẫn Dataset ExDark trên Kaggle

Upload thư mục `E:\PythonFile\Project\Low-Light-Object-Detection\dataset\ExDark` lên Kaggle Datasets (ví dụ tên dataset là `exdark-split`), và upload `E:\PythonFile\Project\LLOD-Benchmark-Model` lên Kaggle Datasets (hoặc clone từ GitHub repo của bạn).

```python
!nvidia-smi
!ls -la /kaggle/input/
```

Giả sử:
- Code `LLOD-Benchmark-Model` nằm ở `/kaggle/working/LLOD-Benchmark-Model` (copy từ `/kaggle/input/...` sang `/kaggle/working/` để ghi log/work_dirs thoải mái).
- Ảnh ExDark nằm ở `/kaggle/input/exdark-split/ExDark/images` (gồm `train/`, `val/`, `test/`).

```bash
%%bash
cp -r /kaggle/input/llod-benchmark-model /kaggle/working/LLOD-Benchmark-Model
cd /kaggle/working/LLOD-Benchmark-Model
```

---

## Cell 2: Cài đặt môi trường Python 3.10 thống nhất trên Kaggle

- Nếu chạy **6 model đầu** (FRBNet, YOLA, PE-YOLO, IAT, YES, MASFNet):
```bash
%%bash
cd /kaggle/working/LLOD-Benchmark-Model
bash setup_kaggle.sh
```
- Nếu chạy **thêm model thứ 7 (`FeatEnHancer` - Detectron2)**:
```bash
%%bash
cd /kaggle/working/LLOD-Benchmark-Model
bash setup_kaggle.sh --with-detectron2
```

---

## Cell 3: Chuyển đổi annotation ExDark (Zero-Copy vào `/kaggle/working/ExDark_prepared`)

Không copy ảnh (tiết kiệm tối đa dung lượng đĩa `/kaggle/working`), chỉ tạo file annotation VOC XML, COCO JSON và MASFNet txt theo đúng split của bạn (`3,000 train / 1,800 val / 2,563 test`). Đã tối ưu đa luồng (`--workers 16`) và có thanh tiến độ `tqdm` (có thể thêm `--formats voc,coco` nếu chưa cần MASFNet):

```bash
%%bash
PY=/kaggle/working/llod_env/bin/python
cd /kaggle/working/LLOD-Benchmark-Model
$PY datasets/prepare_exdark.py \
  --src /kaggle/input/exdark-split/ExDark \
  --dst /kaggle/working/ExDark_prepared \
  --workers 16
```

---

## Cell 4: Tải Pretrained Weights (tuỳ model bạn định train)

- **FRBNet, YOLA, PE-YOLO, IAT:** tự động tải weight YOLOv3/TOOD COCO từ OpenMMLab trong lần chạy đầu (`LOL_pretrain.pth` của IAT đã có sẵn trong repo).
- **YES (RT-DETR R50vd COCO):**
```bash
%%bash
mkdir -p /kaggle/working/weights
wget -q -O /kaggle/working/weights/rtdetr_r50vd_6x_coco_from_paddle.pth \
  https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r50vd_6x_coco_from_paddle.pth
```
- **MASFNet (YOLOv4-Tiny COCO):**
```bash
%%bash
mkdir -p /kaggle/working/weights
/kaggle/working/llod_env/bin/gdown 1Y2M-nUEL_cHnQeLzgJO_sFBKTegUUAPq \
  -O /kaggle/working/weights/yolov4_tiny_weights_coco.pth
```
- **FeatEnHancer (Featurized Query R-CNN R101):** tải `queryrcnn_r101_cascade_300pro_3x_f7617a4d.pth` từ [Featurized-QueryRCNN](https://github.com/hustvl/Featurized-QueryRCNN) và đặt tại `/kaggle/working/weights/queryrcnn_r101_cascade_300pro_3x_f7617a4d.pth`.

---

## Cell 5: Lệnh Train 2-GPU DDP cho từng Model trên Kaggle T4x2

Mỗi T4 có **15 GB VRAM** (2 x T4 = 30 GB). Toàn bộ script bên dưới đã bật DDP chuẩn (`torch.distributed.run --nproc_per_node=2`) bằng Python 3.10 venv.
> **Mẹo tự động chấm tập Test sau khi train xong:** Bạn chỉ cần thêm cờ `--auto-test` vào cuối bất kỳ lệnh train nào bên dưới (ví dụ `--auto-test` với FRBNet/YOLA/PE-YOLO/IAT/YES/FeatEnHancer, hoặc `--auto-test --test-ann /kaggle/working/ExDark_prepared/masfnet/test.txt` với MASFNet) thì ngay khi train kết thúc, model sẽ tự load checkpoint tốt nhất và đánh giá trên tập `test` (2,563 ảnh).

### 1. FRBNet (NeurIPS 2025)
```bash
%%bash
PY=/kaggle/working/llod_env/bin/python

# YOLOv3-FRBNet (batch 8/GPU x 2 = 16 chuẩn paper, 24 epochs)
$PY /kaggle/working/LLOD-Benchmark-Model/1_FRBNet_NeurIPS2025/train_ddp.py \
  --config yolov3 --gpus 2 --batch-size 8 --num-workers 2 \
  --img-root /kaggle/input/exdark-split/ExDark/images \
  --ann-root /kaggle/working/ExDark_prepared/voc \
  --work-dir /kaggle/working/work_dirs/frbnet_yolov3

# TOOD-FRBNet (batch 4/GPU x 2 = 8 chuẩn paper, 24 epochs)
$PY /kaggle/working/LLOD-Benchmark-Model/1_FRBNet_NeurIPS2025/train_ddp.py \
  --config tood --gpus 2 --batch-size 4 --num-workers 2 \
  --img-root /kaggle/input/exdark-split/ExDark/images \
  --ann-root /kaggle/working/ExDark_prepared/voc \
  --work-dir /kaggle/working/work_dirs/frbnet_tood
```

### 2. YOLA (NeurIPS 2024)
```bash
%%bash
PY=/kaggle/working/llod_env/bin/python

# YOLOv3-YOLA (batch 8/GPU x 2 = 16 chuẩn paper, 24 epochs)
$PY /kaggle/working/LLOD-Benchmark-Model/2_YOLA_NeurIPS2024/train_ddp.py \
  --config yolov3 --gpus 2 --batch-size 8 --auto-scale-lr --num-workers 2 \
  --img-root /kaggle/input/exdark-split/ExDark/images \
  --ann-root /kaggle/working/ExDark_prepared/voc \
  --work-dir /kaggle/working/work_dirs/yola_yolov3

# TOOD-YOLA
$PY /kaggle/working/LLOD-Benchmark-Model/2_YOLA_NeurIPS2024/train_ddp.py \
  --config tood --gpus 2 --batch-size 4 --num-workers 2 \
  --img-root /kaggle/input/exdark-split/ExDark/images \
  --ann-root /kaggle/working/ExDark_prepared/voc \
  --work-dir /kaggle/working/work_dirs/yola_tood
```

### 3. PE-YOLO (2023)
```bash
%%bash
PY=/kaggle/working/llod_env/bin/python

# PE_YOLOV3 (batch 4/GPU x 2 = 8 chuẩn paper, 30 epochs)
$PY /kaggle/working/LLOD-Benchmark-Model/3_PE_YOLO_2023/train_ddp.py \
  --gpus 2 --batch-size 4 --num-workers 2 \
  --img-root /kaggle/input/exdark-split/ExDark/images \
  --ann-root /kaggle/working/ExDark_prepared/voc \
  --work-dir /kaggle/working/work_dirs/pe_yolo
```

### 4. IAT-YOLOv3 (BMVC 2022)
```bash
%%bash
PY=/kaggle/working/llod_env/bin/python

# IAT_YOLOV3 (batch 4/GPU x 2 = 8 chuẩn paper, 25 epochs)
$PY /kaggle/working/LLOD-Benchmark-Model/4_IAT_BMVC2022/train_ddp.py \
  --gpus 2 --batch-size 4 --num-workers 2 \
  --img-root /kaggle/input/exdark-split/ExDark/images \
  --ann-root /kaggle/working/ExDark_prepared/voc \
  --work-dir /kaggle/working/work_dirs/iat_yolo
```

### 5. YES (CVIU 2025)
```bash
%%bash
PY=/kaggle/working/llod_env/bin/python

# RT-DETR R50vd + OBE + EAM (batch 4/GPU x 2 = 8 chuẩn paper, 48 epochs)
$PY /kaggle/working/LLOD-Benchmark-Model/5_YES_CVIU2025/train_ddp.py \
  --gpus 2 --batch-size 4 --num-workers 2 \
  --tuning /kaggle/working/weights/rtdetr_r50vd_6x_coco_from_paddle.pth \
  --img-root /kaggle/input/exdark-split/ExDark/images \
  --ann-root /kaggle/working/ExDark_prepared/coco/annotations \
  --output-dir /kaggle/working/work_dirs/yes_exdark
```

### 6. MASFNet (TGRS 2025)
```bash
%%bash
PY=/kaggle/working/llod_env/bin/python

# MSFNet_Head (global batch 16 -> 8/GPU x 2, 300 epochs, FP16)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -m torch.distributed.run --nproc_per_node=2 --master_port=29506 \
  /kaggle/working/LLOD-Benchmark-Model/6_MASFNet_TGRS2025/train_ddp.py \
  --batch-size 16 --fp16 --num-workers 2 \
  --train-ann /kaggle/working/ExDark_prepared/masfnet/train.txt \
  --val-ann   /kaggle/working/ExDark_prepared/masfnet/val.txt \
  --classes-path /kaggle/working/ExDark_prepared/masfnet/exdark_classes.txt \
  --model-path /kaggle/working/weights/yolov4_tiny_weights_coco.pth \
  --save-dir /kaggle/working/work_dirs/masfnet_exdark
```

### 7. FeatEnHancer (ICCV 2023)
```bash
%%bash
PY=/kaggle/working/llod_env/bin/python

# Featurized Query R-CNN R101 + FeatEnHancer (IMS_PER_BATCH=8 trên 2 GPU, 50k iters)
cd /kaggle/working/LLOD-Benchmark-Model/7_FeatEnHancer_ICCV2023/low-light-object-detection-detectron2
$PY train_exdark_custom.py \
  --config-file configs/exdark_custom.yaml \
  --num-gpus 2 \
  --img-root /kaggle/input/exdark-split/ExDark/images \
  --ann-root /kaggle/working/ExDark_prepared/coco/annotations \
  OUTPUT_DIR /kaggle/working/work_dirs/featenhancer_exdark \
  MODEL.WEIGHTS /kaggle/working/weights/queryrcnn_r101_cascade_300pro_3x_f7617a4d.pth
```

---

## Cell 6: Chạy Evaluate trên tập `test` (2,563 ảnh) sau khi train xong

```bash
%%bash
PY=/kaggle/working/llod_env/bin/python

# Đánh giá FRBNet / YOLA / PE-YOLO / IAT trên tập test:
$PY /kaggle/working/LLOD-Benchmark-Model/1_FRBNet_NeurIPS2025/train_ddp.py \
  --config yolov3 --gpus 2 --num-workers 2 \
  --img-root /kaggle/input/exdark-split/ExDark/images \
  --ann-root /kaggle/working/ExDark_prepared/voc \
  --test-only /kaggle/working/work_dirs/frbnet_yolov3/best_pascal_voc_mAP_epoch_XX.pth

# Đánh giá YES trên tập test:
$PY /kaggle/working/LLOD-Benchmark-Model/5_YES_CVIU2025/train_ddp.py \
  --gpus 1 --test-only --resume /kaggle/working/work_dirs/yes_exdark/checkpoint.pth \
  --img-root /kaggle/input/exdark-split/ExDark/images \
  --ann-root /kaggle/working/ExDark_prepared/coco/annotations \
  --output-dir /kaggle/working/work_dirs/yes_exdark

# Đánh giá MASFNet trên tập test:
$PY /kaggle/working/LLOD-Benchmark-Model/6_MASFNet_TGRS2025/train_ddp.py \
  --eval-only \
  --val-ann /kaggle/working/ExDark_prepared/masfnet/test.txt \
  --classes-path /kaggle/working/ExDark_prepared/masfnet/exdark_classes.txt \
  --model-path /kaggle/working/work_dirs/masfnet_exdark/last_epoch_weights.pth

# Đánh giá FeatEnHancer trên tập test:
cd /kaggle/working/LLOD-Benchmark-Model/7_FeatEnHancer_ICCV2023/low-light-object-detection-detectron2
$PY train_exdark_custom.py \
  --config-file configs/exdark_custom.yaml \
  --num-gpus 2 --eval-only \
  --img-root /kaggle/input/exdark-split/ExDark/images \
  --ann-root /kaggle/working/ExDark_prepared/coco/annotations \
  DATASETS.TEST "('exdark_test',)" \
  MODEL.WEIGHTS /kaggle/working/work_dirs/featenhancer_exdark/model_final.pth
```

> **Mẹo Kaggle:** Nếu session Kaggle sắp hết 12h, dùng `--resume auto` (cho MMDet3) hoặc `--resume .../checkpoint.pth` (cho YES) hoặc `--resume` (cho Detectron2) để tiếp tục train từ checkpoint đã lưu trong `/kaggle/working/work_dirs/`.
