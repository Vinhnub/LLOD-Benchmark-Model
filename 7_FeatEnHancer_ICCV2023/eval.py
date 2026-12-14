"""
Academic Evaluation & Testing Script for FeatEnHancer (ICCV 2023, Detectron2 + Query R-CNN).

Requires Detectron2 (Linux / Kaggle T4x2). Imports detectron2 lazily inside `main()` so
CLI `--help` and syntax checks also work on Windows.
"""

import argparse
import contextlib
import os
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
D2_ROOT = ROOT / "low-light-object-detection-detectron2"
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_utils import (  # noqa: E402
    DEFAULT_PREPARED_ROOT,
    add_common_eval_args,
    finalize_eval_and_metrics,
    get_class_names,
    prepare_output_dirs,
    record_image_predictions,
    resolve_gt_dir,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate / Test FeatEnHancer (ICCV 2023) on Low-Light Object Detection Benchmarks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_eval_args(
        parser,
        default_batch_size=4,
        default_ann_root=f"{DEFAULT_PREPARED_ROOT}/coco/annotations",
    )
    parser.add_argument(
        "--config_file",
        type=str,
        default=str(D2_ROOT / "configs" / "exdark_custom.yaml"),
        help="Path to Detectron2 YAML config file",
    )
    parser.add_argument(
        "--opts",
        default=[],
        nargs=argparse.REMAINDER,
        help="Optional Detectron2 config overrides (KEY VALUE ...)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"Weights file not found: {args.weights}")

    if str(D2_ROOT) not in sys.path:
        sys.path.insert(0, str(D2_ROOT))

    try:
        from detectron2.checkpoint import DetectionCheckpointer
        from detectron2.config import get_cfg
        from detectron2.data import DatasetCatalog, build_detection_test_loader
        from detectron2.data.datasets import register_coco_instances
        from detectron2.modeling import build_model
        from queryrcnn import SparseRCNNDatasetMapper, add_sparsercnn_config
    except ImportError as exc:
        raise RuntimeError(
            "Detectron2 and queryrcnn are required to run FeatEnHancer evaluation "
            "(supported on Linux / Kaggle with --with-detectron2)."
        ) from exc

    device = "cuda" if (args.gpu_mode and torch.cuda.is_available()) else "cpu"
    if args.gpu_mode and not torch.cuda.is_available():
        print("[Warn] CUDA not available, falling back to CPU.")

    cfg = get_cfg()
    add_sparsercnn_config(cfg)
    cfg.merge_from_file(args.config_file)
    if args.opts:
        cfg.merge_from_list(args.opts)

    ds_name = args.dataset.lower()
    d2_ds_name = f"exdark_{args.split}_eval"
    img_dir = str((Path(args.img_root) / args.split).as_posix())
    ann_file = str((Path(args.ann_root) / f"{args.split}.json").as_posix())
    if d2_ds_name not in DatasetCatalog.list():
        register_coco_instances(d2_ds_name, {}, ann_file, img_dir)

    cfg.MODEL.DEVICE = device
    cfg.MODEL.WEIGHTS = args.weights
    cfg.DATALOADER.NUM_WORKERS = int(args.threads)
    cfg.TEST.DETECTIONS_PER_IMAGE = (
        int(args.max_det) if args.max_det is not None else cfg.TEST.DETECTIONS_PER_IMAGE
    )
    cfg.freeze()

    model = build_model(cfg)
    model.eval()
    DetectionCheckpointer(model).load(args.weights)
    print(f"===> Pre-trained model is loaded from: {args.weights}")

    mapper = SparseRCNNDatasetMapper(cfg, is_train=False)
    data_loader = build_detection_test_loader(
        cfg, d2_ds_name, mapper=mapper, batch_size=int(args.batchSize)
    )

    class_names = get_class_names(ds_name)
    gt_dir = resolve_gt_dir(args.gt_dir, ds_name, args.split, img_root=args.img_root)
    _, pred_dir, vis_dir, compare_dir = prepare_output_dirs(
        args.output_dir, "featenhancer", ds_name, args.split,
        args.save_txt, args.save_vis, args.save_compare,
    )

    num_imgs = len(DatasetCatalog.get(d2_ds_name))
    print(
        f"===> Testing featenhancer on {ds_name} [{args.split}] "
        f"({num_imgs} images, device={device})"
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
                outputs = model(batch)

            total_images += len(batch)
            for inp, out in zip(batch, outputs):
                img_path = inp["file_name"]
                inst = out["instances"].to("cpu")
                boxes = inst.pred_boxes.tensor.float().numpy()
                scores = inst.scores.float().numpy()
                labels = inst.pred_classes.numpy()

                if len(scores) > 0:
                    keep = scores >= float(args.conf_thres)
                    boxes = boxes[keep]
                    scores = scores[keep]
                    labels = labels[keep]

                det_np = (
                    np.column_stack([boxes, scores, labels]).astype(np.float32)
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
        model_tag="featenhancer",
        class_names=class_names,
        pred_dir=pred_dir,
        vis_dir=vis_dir,
        compare_dir=compare_dir,
        saved_vis_count=saved_vis_count,
        gt_dir=gt_dir,
    )


if __name__ == "__main__":
    main()
