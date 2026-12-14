import gc
import itertools
import os
os.environ["MPLBACKEND"] = "Agg"
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Set

import torch
import detectron2.utils.comm as comm
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import build_detection_test_loader, build_detection_train_loader
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultTrainer, default_argument_parser, default_setup, launch
from detectron2.evaluation import COCOEvaluator, verify_results
from detectron2.solver.build import maybe_add_gradient_clipping

from queryrcnn import SparseRCNNDatasetMapper, add_sparsercnn_config


class Trainer(DefaultTrainer):
    """Extension of Detectron2 DefaultTrainer adapted to FeatEnHancer + Featurized Query R-CNN."""

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        return COCOEvaluator(dataset_name, cfg, True, output_folder)

    @classmethod
    def build_train_loader(cls, cfg):
        mapper = SparseRCNNDatasetMapper(cfg, is_train=True)
        return build_detection_train_loader(cfg, mapper=mapper)

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        mapper = SparseRCNNDatasetMapper(cfg, is_train=False)
        return build_detection_test_loader(cfg, dataset_name, mapper=mapper)

    @classmethod
    def build_optimizer(cls, cfg, model):
        params: List[Dict[str, Any]] = []
        memo: Set[torch.nn.parameter.Parameter] = set()
        for key, value in model.named_parameters(recurse=True):
            if not value.requires_grad or value in memo:
                continue
            memo.add(value)
            lr = cfg.SOLVER.BASE_LR
            weight_decay = cfg.SOLVER.WEIGHT_DECAY
            if "backbone" in key:
                lr = lr * cfg.SOLVER.BACKBONE_MULTIPLIER
            params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]

        def maybe_add_full_model_gradient_clipping(optim):
            clip_norm_val = cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE
            enable = (
                cfg.SOLVER.CLIP_GRADIENTS.ENABLED
                and cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model"
                and clip_norm_val > 0.0
            )

            class FullModelGradientClippingOptimizer(optim):
                def step(self, closure=None):
                    all_params = itertools.chain(*[x["params"] for x in self.param_groups])
                    torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
                    super().step(closure=closure)

            return FullModelGradientClippingOptimizer if enable else optim

        optimizer_type = cfg.SOLVER.OPTIMIZER
        if optimizer_type == "SGD":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.SGD)(
                params, cfg.SOLVER.BASE_LR, momentum=cfg.SOLVER.MOMENTUM
            )
        elif optimizer_type == "ADAMW":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(
                params, cfg.SOLVER.BASE_LR
            )
        else:
            raise NotImplementedError(f"Unsupported optimizer type: {optimizer_type}")
        if cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE != "full_model":
            optimizer = maybe_add_gradient_clipping(cfg, optimizer)
        return optimizer


def setup(args):
    cfg = get_cfg()
    add_sparsercnn_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    default_setup(cfg, args)
    return cfg


def register_user_exdark(img_root: str, ann_root: str) -> None:
    img_root_p = Path(img_root)
    ann_root_p = Path(ann_root)
    for split in ("train", "val", "test"):
        name = f"exdark_{split}"
        ann_file = str(ann_root_p / f"{split}.json")
        img_dir = str(img_root_p / split)
        register_coco_instances(name, {}, ann_file, img_dir)


def main(args):
    cfg = setup(args)
    torch.cuda.empty_cache()

    register_user_exdark(args.img_root, args.ann_root)

    if args.eval_only:
        model = Trainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        res = Trainer.test(cfg, model)
        if comm.is_main_process():
            verify_results(cfg, res)
        comm.synchronize()
        if args.academic_eval and comm.is_main_process():
            eval_script = Path(__file__).resolve().parent.parent / "eval.py"
            split_name = "test" if any("test" in ds for ds in cfg.DATASETS.TEST) else "val"
            eval_out = str(Path(cfg.OUTPUT_DIR) / f"eval_{split_name}")
            eval_cmd = [
                sys.executable,
                str(eval_script),
                "--weights", cfg.MODEL.WEIGHTS,
                "--config_file", args.config_file,
                "--img_root", args.img_root,
                "--ann_root", args.ann_root,
                "--split", split_name,
                "--output_dir", eval_out,
                "--save_json", str(Path(eval_out) / "metrics_coco.json"),
            ]
            subprocess.run(eval_cmd, check=True)
        return res

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)

    torch.cuda.empty_cache()
    gc.collect()
    res = trainer.train()

    if args.auto_test:
        test_cfg = cfg.clone()
        test_cfg.defrost()
        test_cfg.DATASETS.TEST = ("exdark_test",)
        test_cfg.freeze()
        if comm.is_main_process():
            print("\n[Auto-Test] Evaluating final model on exdark_test...")
        test_res = Trainer.test(test_cfg, trainer.model)
        if comm.is_main_process():
            verify_results(test_cfg, test_res)
        comm.synchronize()
        if args.academic_eval and comm.is_main_process():
            ckpt = Path(cfg.OUTPUT_DIR) / "model_final.pth"
            if ckpt.is_file():
                eval_script = Path(__file__).resolve().parent.parent / "eval.py"
                eval_out = str(Path(cfg.OUTPUT_DIR) / "eval_test")
                eval_cmd = [
                    sys.executable,
                    str(eval_script),
                    "--weights", str(ckpt),
                    "--config_file", args.config_file,
                    "--img_root", args.img_root,
                    "--ann_root", args.ann_root,
                    "--split", "test",
                    "--output_dir", eval_out,
                    "--save_json", str(Path(eval_out) / "metrics_coco.json"),
                ]
                subprocess.run(eval_cmd, check=True)
    return res


if __name__ == "__main__":
    parser = default_argument_parser()
    parser.add_argument(
        "--img-root",
        type=str,
        default="E:/PythonFile/Project/Low-Light-Object-Detection/dataset/ExDark/images",
        help="Path to ExDark images directory containing train/, val/, test/",
    )
    parser.add_argument(
        "--ann-root",
        type=str,
        default="E:/PythonFile/Project/LLOD-Benchmark-Model/datasets/ExDark_prepared/coco/annotations",
        help="Path to prepared COCO annotations directory",
    )
    parser.add_argument(
        "--auto-test",
        action="store_true",
        help="Automatically evaluate on exdark_test after training finishes",
    )
    parser.add_argument(
        "--no-academic-eval",
        dest="academic_eval",
        action="store_false",
        help="Skip running unified eval.py academic report after Detectron2 test",
    )
    parser.set_defaults(academic_eval=True)
    args = parser.parse_args()
    if not args.config_file:
        args.config_file = str(Path(__file__).resolve().parent / "configs" / "exdark_custom.yaml")

    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url="auto",
        args=(args,),
    )
