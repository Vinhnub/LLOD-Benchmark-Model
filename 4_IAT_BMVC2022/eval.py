"""
Academic Evaluation & Testing Script for IAT-YOLOv3 (BMVC 2022).

Runs IAT_YOLOV3 inference on ExDark/custom benchmarks and computes academic metrics
(`mAP@0.50`, `mAP@0.75`, `mAP@0.50:0.95`, Precision, Recall) via `measure.py`.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_utils import DEFAULT_PREPARED_ROOT, add_common_eval_args, run_mmdet3_eval  # noqa: E402

CFG_PATH = ROOT / "configs_exdark" / "yolov3_iat_exdark.py"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate / Test IAT-YOLOv3 (BMVC 2022) on Low-Light Object Detection Benchmarks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_eval_args(
        parser,
        default_batch_size=8,
        default_ann_root=f"{DEFAULT_PREPARED_ROOT}/voc",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_mmdet3_eval(
        paper_dir=ROOT,
        cfg_path=CFG_PATH,
        model_tag="iat_yolo",
        args=args,
    )
