"""
Academic Evaluation & Testing Script for YES (CVIU 2025, RT-DETR-R50vd + OBE + EAM).

Runs batched inference on ExDark/COCO splits, exports per-image `.txt` predictions,
visualizations / GT-vs-Output comparisons, and computes academic metrics via `measure.py`.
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate / Test YES (CVIU 2025) on Low-Light Object Detection Benchmarks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_eval_args(
        parser,
        default_batch_size=8,
        default_ann_root=f"{DEFAULT_PREPARED_ROOT}/coco/annotations",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "yes" / "yes_exdark_custom.yml"),
        help="Path to YES YAML config file",
    )
    parser.add_argument(
        "--use_ema",
        type=_str2bool,
        default=True,
        help="Prefer EMA weights from checkpoint when available",
    )
    return parser.parse_args()


def _load_yes_weights(model: torch.nn.Module, weights_path: str, use_ema: bool = True) -> None:
    ckpt = torch.load(weights_path, map_location="cpu")
    state_dict = None
    src_desc = "raw"
    if isinstance(ckpt, dict):
        if use_ema and isinstance(ckpt.get("ema"), dict) and "module" in ckpt["ema"]:
            state_dict = ckpt["ema"]["module"]
            src_desc = "ema.module"
        elif "model" in ckpt and isinstance(ckpt["model"], dict):
            state_dict = ckpt["model"]
            src_desc = "model"
        elif "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            state_dict = ckpt["state_dict"]
            src_desc = "state_dict"
        else:
            state_dict = ckpt
    else:
        raise ValueError(f"Unsupported checkpoint format in {weights_path}")

    cleaned = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(
        f"===> Pre-trained model ({src_desc}) is loaded from: {weights_path} "
        f"(missing={len(missing)}, unexpected={len(unexpected)})"
    )


def main():
    args = parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"Weights file not found: {args.weights}")

    # YES imports DCN from mmcv.ops
    from mmcv.ops import DeformConv2dPack as _DCN  # noqa: F401
    from src.core import YAMLConfig

    device = "cuda" if (args.gpu_mode and torch.cuda.is_available()) else "cpu"
    if args.gpu_mode and not torch.cuda.is_available():
        print("[Warn] CUDA not available, falling back to CPU.")

    img_root = Path(args.img_root).as_posix().rstrip("/")
    ann_root = Path(args.ann_root).as_posix().rstrip("/")
    ds_name = args.dataset.lower()
    class_names = get_class_names(ds_name)

    orig_cwd = os.getcwd()
    os.chdir(str(ROOT))
    try:
        cfg = YAMLConfig(args.config)
        if "PResNet" in cfg.yaml_cfg:
            cfg.yaml_cfg["PResNet"]["pretrained"] = False

        test_dl_cfg = cfg.yaml_cfg["test_dataloader"]
        test_dl_cfg["batch_size"] = int(args.batchSize)
        test_dl_cfg["num_workers"] = int(args.threads)
        test_dl_cfg["shuffle"] = False
        test_dl_cfg["drop_last"] = False
        test_dl_cfg["dataset"]["img_folder"] = f"{img_root}/{args.split}"
        test_dl_cfg["dataset"]["ann_file"] = f"{ann_root}/{args.split}.json"

        model = cfg.model
        postprocessor = cfg.postprocessor
        _load_yes_weights(model, args.weights, use_ema=args.use_ema)
        model = model.to(device).eval()

        data_loader = cfg.test_dataloader
        dataset = data_loader.dataset
    finally:
        os.chdir(orig_cwd)

    gt_dir = resolve_gt_dir(args.gt_dir, ds_name, args.split, img_root=args.img_root)
    _, pred_dir, vis_dir, compare_dir = prepare_output_dirs(
        args.output_dir, "yes_rtdetr", ds_name, args.split,
        args.save_txt, args.save_vis, args.save_compare,
    )

    print(
        f"===> Testing yes_rtdetr on {ds_name} [{args.split}] "
        f"({len(dataset)} images, device={device})"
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
        for samples, targets in tqdm(data_loader, desc=f"Testing [{args.split}]"):
            samples = samples.to(device, non_blocking=True)
            orig_target_sizes = torch.stack(
                [t["orig_size"] for t in targets], dim=0
            ).to(device)

            amp_ctx = (
                torch.cuda.amp.autocast(enabled=use_half)
                if is_cuda
                else contextlib.nullcontext()
            )
            with amp_ctx:
                outputs = model(samples)

            results_list = postprocessor(
                {k: (v.float() if torch.is_tensor(v) else v) for k, v in outputs.items()},
                orig_target_sizes,
            )
            total_images += len(targets)

            for target, res in zip(targets, results_list):
                img_id = int(target["image_id"].item())
                file_name = dataset.coco.imgs[img_id]["file_name"]
                img_path = os.path.join(dataset.img_folder, file_name)

                boxes = res["boxes"].detach().float().cpu().numpy()
                scores = res["scores"].detach().float().cpu().numpy()
                labels = res["labels"].detach().cpu().numpy()

                if len(scores) > 0:
                    keep = scores >= float(args.conf_thres)
                    boxes = boxes[keep]
                    scores = scores[keep]
                    labels = labels[keep]

                if args.max_det is not None and len(scores) > args.max_det:
                    order = np.argsort(scores)[::-1][: int(args.max_det)]
                    boxes = boxes[order]
                    scores = scores[order]
                    labels = labels[order]

                if len(scores) > 0:
                    det_np = np.column_stack([boxes, scores, labels]).astype(np.float32)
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

    finalize_eval_and_metrics(
        preds_dict=in_memory_preds,
        total_images=total_images,
        total_infer_time=total_infer_time,
        args=args,
        model_tag="yes_rtdetr",
        class_names=class_names,
        pred_dir=pred_dir,
        vis_dir=vis_dir,
        compare_dir=compare_dir,
        saved_vis_count=saved_vis_count,
        gt_dir=gt_dir,
    )


if __name__ == "__main__":
    main()
