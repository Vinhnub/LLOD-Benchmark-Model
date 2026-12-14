"""
Shared Evaluation, Prediction Export, Visualization, and MMDet3 Inference Utilities
for all 7 models in LLOD-Benchmark-Model.

Matches the CLI, output format, visualization panels, and academic metric computation
of `E:/PythonFile/Project/Low-Light-Object-Detection/eval.py` + `measure.py`.
"""

import argparse
import contextlib
import importlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

from measure import (
    DARKFACE_CLASSES,
    EXDARK_CLASSES,
    VOC_CLASSES,
    metrics,
    parse_ground_truth_file,
)


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_EXDARK_IMG_ROOT = "E:/PythonFile/Project/Low-Light-Object-Detection/dataset/ExDark/images"
DEFAULT_EXDARK_GT_ROOT = "E:/PythonFile/Project/Low-Light-Object-Detection/dataset/ExDark/labels_raw"
DEFAULT_PREPARED_ROOT = (REPO_ROOT / "datasets" / "ExDark_prepared").as_posix()

COLOR_PALETTE = [
    (0, 255, 255), (255, 128, 0), (50, 255, 50), (0, 165, 255),
    (255, 0, 255), (255, 255, 0), (0, 75, 255), (180, 105, 255),
    (0, 215, 255), (226, 43, 138), (128, 255, 0), (0, 128, 255),
]


def _str2bool(v):
    if isinstance(v, bool):
        return v
    if str(v).lower() in ("yes", "true", "t", "y", "1"):
        return True
    if str(v).lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def get_class_names(dataset: str, num_classes: Optional[int] = None) -> List[str]:
    ds = dataset.lower()
    if ds == "exdark":
        return list(EXDARK_CLASSES)
    if ds == "darkface":
        return list(DARKFACE_CLASSES)
    if ds == "voc":
        return list(VOC_CLASSES)
    if num_classes is None:
        return list(EXDARK_CLASSES)
    return [str(i) for i in range(num_classes)]


def _ensure_parent_dir(file_path: str) -> None:
    """Create parent directory for `file_path` if non-empty."""
    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _draw_boxes(
    img: np.ndarray,
    boxes: np.ndarray,
    class_names: List[str],
    show_conf: bool = True,
    conf_thres: float = 0.0,
    line_thickness: int = 1,
    show_labels: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Draw bounding boxes onto a copy of `img`.

    Args:
        img: BGR uint8 image array.
        boxes: Array of shape (N, 6) `[x1, y1, x2, y2, conf, cls_id]`
               or (N, 5) `[x1, y1, x2, y2, cls_id]`.
    """
    canvas = img.copy()
    if boxes is None or len(boxes) == 0:
        return canvas, 0

    h, w = canvas.shape[:2]
    font_scale = max(0.32, min(0.45, min(h, w) / 1400.0))
    font_thickness = 1
    box_thickness = max(1, int(line_thickness))
    drawn = 0

    for row in boxes:
        x1, y1, x2, y2 = row[0], row[1], row[2], row[3]
        conf = float(row[4]) if len(row) >= 6 else 1.0
        cls_id = int(row[5]) if len(row) >= 6 else int(row[4])

        if show_conf and conf < conf_thres:
            continue

        x1_i = max(0, min(int(round(float(x1))), w - 1))
        y1_i = max(0, min(int(round(float(y1))), h - 1))
        x2_i = max(0, min(int(round(float(x2))), w - 1))
        y2_i = max(0, min(int(round(float(y2))), h - 1))
        if x2_i <= x1_i or y2_i <= y1_i:
            continue

        color = COLOR_PALETTE[cls_id % len(COLOR_PALETTE)]
        cv2.rectangle(canvas, (x1_i, y1_i), (x2_i, y2_i), color, box_thickness)

        if show_labels:
            cname = class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)
            label = f"{cname} {conf:.2f}" if show_conf else cname
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
            )
            tag_h = th + baseline + 2
            tag_w = tw + 4
            by2 = min(h, max(y1_i, tag_h))
            by1 = max(0, by2 - tag_h)
            bx1 = min(x1_i, max(0, w - tag_w))
            bx2 = min(w, bx1 + tag_w)

            if bx2 > bx1 and by2 > by1:
                roi = canvas[by1:by2, bx1:bx2]
                color_arr = np.array(color, dtype=np.float32)
                blended = (roi.astype(np.float32) * 0.35 + color_arr * 0.65).astype(np.uint8)
                roi[:] = blended
                mean_bgr = blended.reshape(-1, 3).mean(axis=0)
                brightness = mean_bgr[0] * 0.114 + mean_bgr[1] * 0.587 + mean_bgr[2] * 0.299
                text_color = (0, 0, 0) if brightness > 135 else (255, 255, 255)
                cv2.putText(
                    canvas,
                    label,
                    (bx1 + 2, by2 - baseline - 1),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    text_color,
                    font_thickness,
                    cv2.LINE_AA,
                )

        drawn += 1

    return canvas, drawn


def _put_header_text(
    canvas: np.ndarray,
    text: str,
    fallback_text: str,
    x_offset: int,
    panel_w: int,
    header_h: int,
    color: Tuple[int, int, int],
) -> None:
    """Draw centered, auto-fitted header text inside a panel header bar."""
    max_w = max(20, panel_w - 16)
    scale = min(0.65, max(0.35, panel_w / 600.0))
    thickness = 2 if scale >= 0.55 else 1
    chosen = text
    (tw, th), _ = cv2.getTextSize(chosen, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    if tw > max_w:
        chosen = fallback_text
        (tw, th), _ = cv2.getTextSize(chosen, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    while tw > max_w and scale > 0.28:
        scale -= 0.04
        thickness = 1
        (tw, th), _ = cv2.getTextSize(chosen, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)

    tx = x_offset + max(4, (panel_w - tw) // 2)
    ty = max(th + 2, (header_h + th) // 2 - 1)
    cv2.putText(
        canvas,
        chosen,
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_detections(
    img_path: str,
    detections: np.ndarray,
    class_names: List[str],
    save_path: str,
    vis_conf: float = 0.25,
    img: Optional[np.ndarray] = None,
    line_thickness: int = 1,
    show_labels: bool = True,
) -> None:
    """Draw predicted bounding boxes above `vis_conf` onto the original image."""
    if img is None:
        img = cv2.imread(img_path)
    if img is None:
        return

    annotated, _ = _draw_boxes(
        img,
        detections,
        class_names,
        show_conf=True,
        conf_thres=vis_conf,
        line_thickness=line_thickness,
        show_labels=show_labels,
    )
    _ensure_parent_dir(save_path)
    cv2.imwrite(save_path, annotated)


def draw_comparison(
    img_path: str,
    gt_boxes: np.ndarray,
    detections: np.ndarray,
    class_names: List[str],
    save_path: str,
    vis_conf: float = 0.25,
    img: Optional[np.ndarray] = None,
    line_thickness: int = 1,
    show_labels: bool = True,
) -> None:
    """
    Save a side-by-side comparison image with Ground Truth boxes on the left
    and predicted Output boxes (above `vis_conf`) on the right.
    """
    if img is None:
        img = cv2.imread(img_path)
    if img is None:
        return

    h, w = img.shape[:2]
    gt_panel, n_gt = _draw_boxes(
        img,
        gt_boxes,
        class_names,
        show_conf=False,
        line_thickness=line_thickness,
        show_labels=show_labels,
    )
    pred_panel, n_pred = _draw_boxes(
        img,
        detections,
        class_names,
        show_conf=True,
        conf_thres=vis_conf,
        line_thickness=line_thickness,
        show_labels=show_labels,
    )

    header_h = max(28, min(48, int(round(h * 0.08))))
    gap = 4
    canvas = np.full((h + header_h, w * 2 + gap, 3), 30, dtype=np.uint8)
    canvas[:, w : w + gap] = (140, 140, 140)
    cv2.line(canvas, (0, header_h - 1), (w * 2 + gap - 1, header_h - 1), (90, 90, 90), 1)

    canvas[header_h:, :w] = gt_panel
    canvas[header_h:, w + gap :] = pred_panel

    _put_header_text(
        canvas,
        f"Ground Truth ({n_gt})",
        f"GT ({n_gt})",
        0,
        w,
        header_h,
        (100, 255, 100),
    )
    _put_header_text(
        canvas,
        f"Output ({n_pred}, conf>={vis_conf:.2f})",
        f"Output ({n_pred})",
        w + gap,
        w,
        header_h,
        (0, 255, 255),
    )

    _ensure_parent_dir(save_path)
    cv2.imwrite(save_path, canvas)


def resolve_gt_dir(gt_dir: str, dataset: str, split: str, img_root: str = "") -> str:
    """Resolve the ground-truth label directory for the requested dataset and split."""
    if gt_dir:
        return gt_dir

    ds = dataset.lower()
    candidates = []
    if img_root:
        img_parent = Path(img_root).parent
        candidates.append(img_parent / "labels_raw" / split)
        candidates.append(img_parent / "labels" / split)
        candidates.append(img_parent / "label")

    if ds == "exdark":
        candidates.extend([
            Path(DEFAULT_EXDARK_GT_ROOT) / split,
            Path(f"./dataset/ExDark/labels_raw/{split}"),
        ])
    elif ds == "darkface":
        candidates.extend([
            Path(f"./dataset/DarkFace/labels_raw/{split}"),
            Path("./dataset/DarkFace/label"),
        ])
    elif ds == "voc":
        candidates.append(Path(f"./dataset/VOC/labels/{split}"))
    else:
        candidates.append(Path(f"./dataset/custom/labels/{split}"))

    for cand in candidates:
        if cand.exists():
            return str(cand)
    return str(candidates[0]) if candidates else ""


def load_gt_boxes_from_dir(
    img_path: str,
    gt_dir: Optional[str],
    class_names: List[str],
    dataset_type: str = "exdark",
) -> np.ndarray:
    """Load Ground Truth boxes `[x1, y1, x2, y2, 1.0, cls_id]` from `gt_dir` for comparison plots."""
    if not gt_dir or not os.path.isdir(gt_dir):
        return np.zeros((0, 6), dtype=np.float32)

    class_to_id: Dict[str, int] = {}
    for i, name in enumerate(class_names):
        class_to_id[name] = i
        class_to_id[name.lower()] = i

    img_name = Path(img_path).name
    stem = Path(img_path).stem
    for cand in (
        os.path.join(gt_dir, f"{stem}.txt"),
        os.path.join(gt_dir, f"{img_name}.txt"),
    ):
        if os.path.exists(cand):
            parsed = parse_ground_truth_file(cand, dataset_type=dataset_type)
            rows = []
            for c_label, box in parsed:
                if isinstance(c_label, int):
                    cid = c_label
                elif str(c_label).isdigit():
                    cid = int(c_label)
                else:
                    cid = class_to_id.get(str(c_label).strip().lower(), -1)
                if 0 <= cid < len(class_names):
                    rows.append([box[0], box[1], box[2], box[3], 1.0, float(cid)])
            if rows:
                return np.asarray(rows, dtype=np.float32)
            return np.zeros((0, 6), dtype=np.float32)

    return np.zeros((0, 6), dtype=np.float32)


def prepare_output_dirs(
    output_dir: str,
    model_tag: str,
    dataset: str,
    split: str,
    save_txt: bool,
    save_vis: bool,
    save_compare: bool,
) -> Tuple[str, str, Optional[str], Optional[str]]:
    """Create and clean output directories for predictions and visualizations."""
    out_root = output_dir or os.path.join(
        str(REPO_ROOT), "results", "eval", model_tag, f"{dataset.lower()}_{split}"
    )
    pred_dir = os.path.join(out_root, "preds")
    vis_dir = os.path.join(out_root, "visualized") if save_vis else None
    compare_dir = os.path.join(out_root, "compare") if save_compare else None

    if save_txt:
        os.makedirs(pred_dir, exist_ok=True)
        for old_f in os.listdir(pred_dir):
            if old_f.endswith(".txt"):
                try:
                    os.remove(os.path.join(pred_dir, old_f))
                except OSError:
                    pass
    if vis_dir:
        os.makedirs(vis_dir, exist_ok=True)
    if compare_dir:
        os.makedirs(compare_dir, exist_ok=True)

    return out_root, pred_dir, vis_dir, compare_dir


def record_image_predictions(
    img_path: str,
    det_np: np.ndarray,
    class_names: List[str],
    pred_dir: str,
    in_memory_preds: Dict[str, list],
    save_txt: bool,
    save_vis: bool,
    vis_dir: Optional[str],
    save_compare: bool,
    compare_dir: Optional[str],
    gt_dir: Optional[str],
    dataset_type: str,
    vis_conf: float,
    vis_max: int,
    saved_vis_count: int,
    vis_thickness: int,
    vis_labels: bool,
) -> int:
    """
    Record predictions in memory, optionally write `<stem>.txt`, and optionally render
    output / GT-vs-Output comparison images.
    """
    stem = Path(img_path).stem
    pred_lines = []
    stem_preds = []

    if det_np is not None and len(det_np) > 0:
        for row in det_np:
            x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            score, cls_id = float(row[4]), int(row[5])
            stem_preds.append((cls_id, score, [x1, y1, x2, y2]))
            if save_txt and pred_dir:
                cname = class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)
                pred_lines.append(
                    f"{cname} {score:.6f} {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f}\n"
                )
    else:
        det_np = np.zeros((0, 6), dtype=np.float32)

    in_memory_preds[stem] = stem_preds

    if save_txt and pred_dir:
        with open(os.path.join(pred_dir, f"{stem}.txt"), "w", encoding="utf-8") as pf:
            pf.writelines(pred_lines)

    do_vis = bool(save_vis and vis_dir)
    do_compare = bool(save_compare and compare_dir)
    if (do_vis or do_compare) and (vis_max < 0 or saved_vis_count < vis_max):
        orig_img = cv2.imread(img_path)
        if orig_img is not None:
            img_name = Path(img_path).name
            if do_vis and vis_dir:
                draw_detections(
                    img_path,
                    det_np,
                    class_names,
                    os.path.join(vis_dir, img_name),
                    vis_conf=vis_conf,
                    img=orig_img,
                    line_thickness=vis_thickness,
                    show_labels=vis_labels,
                )
            if do_compare and compare_dir:
                gt_np = load_gt_boxes_from_dir(
                    img_path, gt_dir=gt_dir, class_names=class_names, dataset_type=dataset_type
                )
                draw_comparison(
                    img_path,
                    gt_np,
                    det_np,
                    class_names,
                    os.path.join(compare_dir, img_name),
                    vis_conf=vis_conf,
                    img=orig_img,
                    line_thickness=vis_thickness,
                    show_labels=vis_labels,
                )
            saved_vis_count += 1

    return saved_vis_count


def add_common_eval_args(
    parser: argparse.ArgumentParser,
    default_batch_size: int = 8,
    default_ann_root: str = "",
) -> argparse.ArgumentParser:
    """Register unified evaluation arguments matching `Low-Light-Object-Detection/eval.py`."""
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to trained checkpoint (.pth / .pt)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="exdark",
        choices=["exdark", "darkface", "voc", "custom"],
        help="Dataset name",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "val", "train"],
        help="Dataset split to evaluate on (default: test)",
    )
    parser.add_argument(
        "--img_root",
        type=str,
        default=DEFAULT_EXDARK_IMG_ROOT,
        help="Path to ExDark images directory containing train/, val/, test/",
    )
    parser.add_argument(
        "--ann_root",
        type=str,
        default=default_ann_root,
        help="Path to prepared dataset annotations directory",
    )
    parser.add_argument(
        "--gt_dir",
        type=str,
        default="",
        help="Optional override path to ground truth labels directory",
    )
    parser.add_argument("--batchSize", type=int, default=default_batch_size, help="Evaluation batch size")
    parser.add_argument("--threads", type=int, default=0, help="DataLoader workers (0 avoids Windows paging file overhead)")
    parser.add_argument(
        "--conf_thres",
        type=float,
        default=0.001,
        help="Minimum confidence threshold kept for evaluation",
    )
    parser.add_argument(
        "--iou_thres",
        type=float,
        default=None,
        help="Optional NMS IoU threshold override (uses model paper default if omitted)",
    )
    parser.add_argument(
        "--score_thr",
        type=float,
        default=None,
        help="Optional pre-NMS / detector score threshold override (uses model paper default if omitted)",
    )
    parser.add_argument(
        "--max_det",
        type=int,
        default=None,
        help="Optional max detections per image override (uses model paper default if omitted)",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="coco",
        choices=["coco", "voc"],
        help="AP interpolation protocol: 'coco' (101-point) or 'voc' (continuous AUC)",
    )
    parser.add_argument(
        "--half",
        type=_str2bool,
        default=False,
        help="Use FP16 half precision on CUDA",
    )
    parser.add_argument("--gpu_mode", type=_str2bool, default=True, help="Use CUDA GPU")
    parser.add_argument(
        "--save_txt",
        type=_str2bool,
        default=True,
        help="Save per-image prediction .txt files",
    )
    parser.add_argument(
        "--save_vis",
        type=_str2bool,
        default=False,
        help="Save visualized images with predicted bounding boxes",
    )
    parser.add_argument(
        "--save_compare",
        type=_str2bool,
        default=False,
        help="Save side-by-side comparison images (Ground Truth vs Output bounding boxes)",
    )
    parser.add_argument(
        "--vis_conf",
        type=float,
        default=0.25,
        help="Confidence threshold for drawing predicted boxes when --save_vis or --save_compare is True",
    )
    parser.add_argument(
        "--vis_max",
        type=int,
        default=-1,
        help="Maximum number of visualized/compare images to save (-1 saves all)",
    )
    parser.add_argument(
        "--vis_thickness",
        type=int,
        default=1,
        help="Bounding box line thickness in pixels for --save_vis / --save_compare",
    )
    parser.add_argument(
        "--vis_labels",
        type=_str2bool,
        default=True,
        help="Draw compact class/confidence tags on boxes for --save_vis / --save_compare",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="Directory to save predictions/visualizations (default: ./results/eval/<model>/<dataset>_<split>)",
    )
    parser.add_argument(
        "--save_json",
        type=str,
        default="",
        help="Optional path to save evaluation metrics as JSON",
    )
    return parser


def finalize_eval_and_metrics(
    preds_dict: Dict[str, list],
    total_images: int,
    total_infer_time: float,
    args: argparse.Namespace,
    model_tag: str,
    class_names: List[str],
    pred_dir: str,
    vis_dir: Optional[str],
    compare_dir: Optional[str],
    saved_vis_count: int,
    gt_dir: str,
) -> Optional[Dict[str, Any]]:
    """Print inference timing, compute academic metrics via `measure.py`, and optionally save JSON."""
    ms_per_img = (total_infer_time / total_images) * 1000.0 if total_images > 0 else 0.0
    fps = total_images / total_infer_time if (total_images > 0 and total_infer_time > 0) else 0.0

    if total_images > 0 and total_infer_time > 0:
        print(
            f"===> End evaluation ({total_images} images): "
            f"{ms_per_img:.2f} ms/img | {fps:.2f} FPS"
        )
    if args.save_txt and pred_dir:
        print(f"===> Prediction .txt files saved to: {pred_dir}")
    if args.save_vis and vis_dir:
        print(f"===> Visualized output images ({saved_vis_count}) saved to: {vis_dir}")
    if args.save_compare and compare_dir:
        print(f"===> Comparison (GT vs Output) images ({saved_vis_count}) saved to: {compare_dir}")

    results = None
    if gt_dir and os.path.exists(gt_dir):
        results = metrics(
            pred_dir=pred_dir,
            label_dir=gt_dir,
            class_names=class_names,
            dataset_type=args.dataset.lower(),
            method=args.method,
            conf_thres=args.conf_thres,
            in_memory_preds=preds_dict,
        )
        if args.save_json:
            payload = dict(results)
            payload["eval_meta"] = {
                "model": model_tag,
                "weights": str(args.weights),
                "dataset": args.dataset.lower(),
                "split": args.split,
                "num_images": total_images,
                "total_infer_time_s": round(total_infer_time, 4),
                "ms_per_img": round(ms_per_img, 4),
                "fps": round(fps, 4),
            }
            os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
            with open(args.save_json, "w", encoding="utf-8") as jf:
                json.dump(payload, jf, indent=4)
            print(f"===> Evaluation JSON saved to: {args.save_json}")
    else:
        print(f"[Warn] Ground truth directory not found at '{gt_dir}'. Skipping metric calculation.")

    return results


def _drop_load_annotations(pipeline: list) -> list:
    """Remove LoadAnnotations from inference pipeline so XML parsing isn't needed."""
    cleaned = []
    for step in pipeline:
        if isinstance(step, dict) and step.get("type") == "LoadAnnotations":
            continue
        cleaned.append(step)
    return cleaned


def run_mmdet3_eval(
    paper_dir: Path,
    cfg_path: Path,
    model_tag: str,
    args: argparse.Namespace,
) -> Optional[Dict[str, Any]]:
    """
    Unified inference + academic evaluation runner for MMDetection 3.3 models
    (FRBNet, YOLA, PE-YOLO, IAT-YOLOv3).
    """
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"Weights file not found: {args.weights}")

    shared_mmdet = REPO_ROOT / "shared_mmdetection"
    for p in (str(shared_mmdet), str(paper_dir)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    # Clear cached mmdet_plugin from any previously imported paper
    for k in list(sys.modules.keys()):
        if k == "mmdet_plugin" or k.startswith("mmdet_plugin."):
            del sys.modules[k]

    from mmengine.config import Config
    from mmengine.runner import Runner, load_checkpoint
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules

    register_all_modules(init_default_scope=True)
    importlib.import_module("mmdet_plugin")

    device = "cuda" if (args.gpu_mode and torch.cuda.is_available()) else "cpu"
    if args.gpu_mode and not torch.cuda.is_available():
        print("[Warn] CUDA not available, falling back to CPU.")

    cfg = Config.fromfile(str(cfg_path))
    # Prevent external weight downloads or relative pre_encoder checkpoints during eval
    cfg.load_from = None
    if hasattr(cfg.model, "backbone") and "init_cfg" in cfg.model.backbone:
        cfg.model.backbone.init_cfg = None
    if hasattr(cfg.model, "pre_encoder") and "init_cfg" in cfg.model.pre_encoder:
        cfg.model.pre_encoder.init_cfg = None

    # Apply test_cfg overrides only when explicitly requested
    if hasattr(cfg.model, "test_cfg") and cfg.model.test_cfg is not None:
        if args.score_thr is not None:
            cfg.model.test_cfg.score_thr = float(args.score_thr)
        if args.iou_thres is not None and "nms" in cfg.model.test_cfg:
            cfg.model.test_cfg.nms.iou_threshold = float(args.iou_thres)
        if args.max_det is not None:
            cfg.model.test_cfg.max_per_img = int(args.max_det)

    img_root_posix = Path(args.img_root).as_posix()
    ann_root_posix = Path(args.ann_root).as_posix()

    dl_cfg = cfg.test_dataloader.copy()
    dl_cfg.batch_size = int(args.batchSize)
    dl_cfg.num_workers = int(args.threads)
    dl_cfg.persistent_workers = bool(args.threads > 0)
    dl_cfg.dataset.data_root = ann_root_posix
    dl_cfg.dataset.ann_file = f"{args.split}.txt"
    dl_cfg.dataset.data_prefix.img_path = img_root_posix
    if hasattr(dl_cfg.dataset, "pipeline") and dl_cfg.dataset.pipeline:
        dl_cfg.dataset.pipeline = _drop_load_annotations(list(dl_cfg.dataset.pipeline))

    os.environ["EXDARK_IMG_ROOT"] = img_root_posix
    os.environ["EXDARK_ANN_ROOT"] = ann_root_posix

    data_loader = Runner.build_dataloader(dl_cfg)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, args.weights, map_location="cpu", strict=False)
    print(f"===> Pre-trained model is loaded from: {args.weights}")

    model = model.to(device).eval()

    ds_name = args.dataset.lower()
    class_names = get_class_names(ds_name)
    gt_dir = resolve_gt_dir(args.gt_dir, ds_name, args.split, img_root=args.img_root)
    _, pred_dir, vis_dir, compare_dir = prepare_output_dirs(
        args.output_dir, model_tag, ds_name, args.split,
        args.save_txt, args.save_vis, args.save_compare,
    )

    print(
        f"===> Testing {model_tag} on {ds_name} [{args.split}] "
        f"({len(data_loader.dataset)} images, device={device})"
    )

    is_cuda = device.startswith("cuda")
    use_half = bool(args.half and is_cuda)

    in_memory_preds: Dict[str, list] = {}
    total_images = 0
    saved_vis_count = 0

    if is_cuda:
        torch.cuda.synchronize()
    t_start = time.perf_counter()

    with torch.no_grad():
        for batch in tqdm(data_loader, desc=f"Testing [{args.split}]"):
            amp_ctx = (
                torch.cuda.amp.autocast(enabled=use_half)
                if is_cuda
                else contextlib.nullcontext()
            )
            with amp_ctx:
                data = model.data_preprocessor(batch, training=False)
                results_list = model.predict(data["inputs"], data["data_samples"], rescale=True)

            total_images += len(results_list)
            for sample in results_list:
                img_path = sample.img_path
                pred = sample.pred_instances
                bboxes = pred.bboxes.detach().float().cpu().numpy()
                scores = pred.scores.detach().float().cpu().numpy()
                labels = pred.labels.detach().cpu().numpy()

                if len(scores) > 0:
                    keep = scores >= float(args.conf_thres)
                    bboxes = bboxes[keep]
                    scores = scores[keep]
                    labels = labels[keep]

                if len(scores) > 0:
                    det_np = np.column_stack([bboxes, scores, labels]).astype(np.float32)
                else:
                    det_np = np.zeros((0, 6), dtype=np.float32)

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

    return finalize_eval_and_metrics(
        preds_dict=in_memory_preds,
        total_images=total_images,
        total_infer_time=total_infer_time,
        args=args,
        model_tag=model_tag,
        class_names=class_names,
        pred_dir=pred_dir,
        vis_dir=vis_dir,
        compare_dir=compare_dir,
        saved_vis_count=saved_vis_count,
        gt_dir=gt_dir,
    )
