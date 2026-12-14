"""
Academic Evaluation & Testing Script for MASFNet (TGRS 2025).

Runs batched MSFNet_Head inference, applies DecodeBox + per-image NMS, converts
[top, left, bottom, right] to [x1, y1, x2, y2], exports `.txt` predictions and
visualizations, and computes academic metrics via `measure.py`.
"""

import argparse
import contextlib
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_utils import (  # noqa: E402
    DEFAULT_PREPARED_ROOT,
    _str2bool,
    add_common_eval_args,
    finalize_eval_and_metrics,
    get_class_names,
    prepare_output_dirs,
    record_image_predictions,
    resolve_gt_dir,
)
from nets.yolo import MSFNet_Head  # noqa: E402
from utils.utils import cvtColor, get_anchors, get_classes, preprocess_input, resize_image  # noqa: E402
from utils.utils_bbox import DecodeBox  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate / Test MASFNet (TGRS 2025) on Low-Light Object Detection Benchmarks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_eval_args(
        parser,
        default_batch_size=8,
        default_ann_root=f"{DEFAULT_PREPARED_ROOT}/masfnet",
    )
    parser.add_argument(
        "--ann_file",
        type=str,
        default="",
        help="Optional override path to MASFNet split .txt file",
    )
    parser.add_argument(
        "--classes_path",
        type=str,
        default=f"{DEFAULT_PREPARED_ROOT}/masfnet/exdark_classes.txt",
        help="Path to MASFNet class names file",
    )
    parser.add_argument(
        "--anchors_path",
        type=str,
        default=str(ROOT / "model_data" / "yolo_anchors.txt"),
        help="Path to yolo_anchors.txt",
    )
    parser.add_argument(
        "--input_shape",
        type=int,
        nargs=2,
        default=[416, 416],
        help="Model input H W (paper=[416, 416])",
    )
    parser.add_argument("--phi", type=int, default=0, help="Attention type phi (paper=0)")
    parser.add_argument(
        "--letterbox",
        type=_str2bool,
        default=True,
        help="Use letterbox padding during resize (paper=True)",
    )
    return parser.parse_args()


def _resolve_image_paths(args) -> List[str]:
    ann_path = Path(args.ann_file) if args.ann_file else (Path(args.ann_root) / f"{args.split}.txt")
    split_img_dir = Path(args.img_root) / args.split

    img_paths: List[str] = []
    if ann_path.is_file():
        with open(ann_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw_path = line.split()[0]
                if os.path.exists(raw_path):
                    img_paths.append(raw_path)
                else:
                    fallback = split_img_dir / Path(raw_path).name
                    img_paths.append(str(fallback))
        return img_paths

    if split_img_dir.is_dir():
        return [
            str(p)
            for p in sorted(split_img_dir.iterdir(), key=lambda x: x.name)
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        ]
    raise FileNotFoundError(f"Neither annotation file '{ann_path}' nor image dir '{split_img_dir}' exists.")


def _load_masfnet_weights(model: torch.nn.Module, weights_path: str) -> None:
    ckpt = torch.load(weights_path, map_location="cpu")
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            sd = ckpt["state_dict"]
        elif "model" in ckpt and isinstance(ckpt["model"], dict):
            sd = ckpt["model"]
        else:
            sd = ckpt
    else:
        raise ValueError(f"Unsupported checkpoint format in {weights_path}")

    cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(
        f"===> Pre-trained model is loaded from: {weights_path} "
        f"(missing={len(missing)}, unexpected={len(unexpected)})"
    )


def main():
    args = parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"Weights file not found: {args.weights}")

    device = "cuda" if (args.gpu_mode and torch.cuda.is_available()) else "cpu"
    if args.gpu_mode and not torch.cuda.is_available():
        print("[Warn] CUDA not available, falling back to CPU.")

    ds_name = args.dataset.lower()
    if os.path.exists(args.classes_path):
        class_names, num_classes = get_classes(args.classes_path)
    else:
        class_names = get_class_names(ds_name)
        num_classes = len(class_names)

    anchors, _ = get_anchors(args.anchors_path)
    anchors_mask = [[3, 4, 5], [1, 2, 3]]
    input_shape = list(args.input_shape)

    model = MSFNet_Head(anchors_mask, num_classes, pretrained=False, phi=args.phi)
    _load_masfnet_weights(model, args.weights)
    model = model.to(device).eval()

    bbox_util = DecodeBox(
        anchors,
        num_classes,
        (input_shape[0], input_shape[1]),
        anchors_mask,
    )

    img_paths = _resolve_image_paths(args)
    gt_dir = resolve_gt_dir(args.gt_dir, ds_name, args.split, img_root=args.img_root)
    _, pred_dir, vis_dir, compare_dir = prepare_output_dirs(
        args.output_dir, "masfnet", ds_name, args.split,
        args.save_txt, args.save_vis, args.save_compare,
    )

    nms_iou = float(args.iou_thres) if args.iou_thres is not None else 0.5
    max_det = int(args.max_det) if args.max_det is not None else 100
    infer_conf = float(args.score_thr) if args.score_thr is not None else float(args.conf_thres)

    print(
        f"===> Testing masfnet on {ds_name} [{args.split}] "
        f"({len(img_paths)} images, input_shape={input_shape}, device={device})"
    )

    is_cuda = device.startswith("cuda")
    use_half = bool(args.half and is_cuda)
    in_memory_preds: Dict[str, list] = {}
    total_images = 0
    saved_vis_count = 0
    batch_size = max(1, int(args.batchSize))

    if is_cuda:
        torch.cuda.synchronize()
    t_start = time.perf_counter()

    with torch.no_grad():
        for start in tqdm(range(0, len(img_paths), batch_size), desc=f"Testing [{args.split}]"):
            batch_paths = img_paths[start : start + batch_size]
            batch_tensors = []
            orig_shapes = []
            valid_paths = []

            for p in batch_paths:
                try:
                    with Image.open(p) as im:
                        im_rgb = cvtColor(im)
                        orig_shapes.append(np.array([im_rgb.size[1], im_rgb.size[0]], dtype=np.int32))
                        resized = resize_image(im_rgb, (input_shape[1], input_shape[0]), args.letterbox)
                        arr = preprocess_input(np.array(resized, dtype=np.float32))
                        batch_tensors.append(np.transpose(arr, (2, 0, 1)))
                        valid_paths.append(p)
                except Exception as exc:
                    print(f"[Warn] Failed to read {p}: {exc}")

            if not batch_tensors:
                continue

            imgs = torch.from_numpy(np.stack(batch_tensors, axis=0)).to(device, non_blocking=True)
            amp_ctx = (
                torch.cuda.amp.autocast(enabled=use_half)
                if is_cuda
                else contextlib.nullcontext()
            )
            with amp_ctx:
                outputs = model(imgs)

            decoded = bbox_util.decode_box([o.float() for o in outputs])
            cat_decoded = torch.cat(decoded, dim=1)
            total_images += len(valid_paths)

            for idx, (img_path, img_shape) in enumerate(zip(valid_paths, orig_shapes)):
                # Run NMS per image because yolo_correct_boxes uses that image's (h0, w0)
                nms_out = bbox_util.non_max_suppression(
                    cat_decoded[idx : idx + 1].clone(),
                    num_classes,
                    input_shape,
                    img_shape,
                    args.letterbox,
                    conf_thres=infer_conf,
                    nms_thres=nms_iou,
                )

                res = nms_out[0]
                if res is None or len(res) == 0:
                    det_np = np.zeros((0, 6), dtype=np.float32)
                else:
                    scores = res[:, 4] * res[:, 5]
                    labels = res[:, 6].astype(np.int32)
                    # DecodeBox.yolo_correct_boxes returns [top, left, bottom, right] == [y1, x1, y2, x2]
                    boxes_xyxy = np.column_stack([res[:, 1], res[:, 0], res[:, 3], res[:, 2]])

                    keep = scores >= float(args.conf_thres)
                    boxes_xyxy = boxes_xyxy[keep]
                    scores = scores[keep]
                    labels = labels[keep]

                    if len(scores) > max_det:
                        top_idx = np.argsort(scores)[::-1][:max_det]
                        boxes_xyxy = boxes_xyxy[top_idx]
                        scores = scores[top_idx]
                        labels = labels[top_idx]

                    det_np = (
                        np.column_stack([boxes_xyxy, scores, labels]).astype(np.float32)
                        if len(scores) > 0
                        else np.zeros((0, 6), dtype=np.float32)
                    )

                saved_vis_count = record_image_predictions(
                    img_path=img_path,
                    det_np=det_np,
                    class_names=class_names,
                    pred_dir=pred_dir,
                    in_memory_preds=in_memory_preds,
                    save_txt=args.save_txt,
                    save_vis=args.save_vis,
                    vis_dir=vis_dir,
                    save_compare=args.save_compare,
                    compare_dir=compare_dir,
                    gt_dir=gt_dir if os.path.exists(gt_dir) else None,
                    dataset_type=ds_name,
                    vis_conf=args.vis_conf,
                    vis_max=args.vis_max,
                    saved_vis_count=saved_vis_count,
                    vis_thickness=args.vis_thickness,
                    vis_labels=args.vis_labels,
                )

    if is_cuda:
        torch.cuda.synchronize()
    total_infer_time = time.perf_counter() - t_start

    finalize_eval_and_metrics(
        preds_dict=in_memory_preds,
        total_images=total_images,
        total_infer_time=total_infer_time,
        args=args,
        model_tag="masfnet",
        class_names=class_names,
        pred_dir=pred_dir,
        vis_dir=vis_dir,
        compare_dir=compare_dir,
        saved_vis_count=saved_vis_count,
        gt_dir=gt_dir,
    )


if __name__ == "__main__":
    main()
