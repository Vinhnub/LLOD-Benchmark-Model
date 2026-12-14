"""
Academic Evaluation & Testing Script for FRBNet (NeurIPS 2025).

Supports YOLOv3-FRBNet and TOOD-FRBNet checkpoints (auto-detected from checkpoint metadata/keys
or specified via --config yolov3|tood), outputting per-image .txt predictions, visualizations,
side-by-side GT vs Output comparisons, and COCO/VOC academic metrics via `measure.py`.
"""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_utils import DEFAULT_PREPARED_ROOT, add_common_eval_args, run_mmdet3_eval  # noqa: E402

CONFIG_MAP = {
    "yolov3": ROOT / "configs_exdark" / "yolov3_frbnet_exdark.py",
    "tood": ROOT / "configs_exdark" / "tood_frbnet_exdark.py",
}


def detect_variant(weights_path: str) -> str:
    """Auto-detect whether FRBNet checkpoint uses YOLOv3 or TOOD."""
    ckpt = torch.load(weights_path, map_location="cpu")
    if isinstance(ckpt, dict):
        meta_cfg = str(ckpt.get("meta", {}).get("cfg", ""))
        if "TOODHead" in meta_cfg or "type='ResNet'" in meta_cfg:
            return "tood"
        if "YOLOV3Head" in meta_cfg or "type='Darknet'" in meta_cfg:
            return "yolov3"
        sd = ckpt.get("state_dict", ckpt)
    else:
        sd = {}

    if isinstance(sd, dict):
        keys = sd.keys()
        if any(k.startswith("backbone.layer1.") or "alignment_conv" in k or "cls_decomp" in k for k in keys):
            return "tood"
    return "yolov3"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate / Test FRBNet (NeurIPS 2025) on Low-Light Object Detection Benchmarks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_eval_args(
        parser,
        default_batch_size=8,
        default_ann_root=f"{DEFAULT_PREPARED_ROOT}/voc",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="auto",
        choices=["auto", "yolov3", "tood"],
        help="Detector variant ('auto' inspects checkpoint metadata/keys)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    variant = detect_variant(args.weights) if args.config == "auto" else args.config
    print(f"===> Using FRBNet variant: {variant} ({CONFIG_MAP[variant].name})")
    run_mmdet3_eval(
        paper_dir=ROOT,
        cfg_path=CONFIG_MAP[variant],
        model_tag=f"frbnet_{variant}",
        args=args,
    )
