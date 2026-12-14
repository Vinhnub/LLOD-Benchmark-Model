"""
Unified 1-GPU & 2-GPU (Kaggle T4x2 DDP) Training / Evaluation Launcher for MASFNet (TGRS 2025).
Preserves exact paper hyperparameters from config.py while replacing hardcoded paths with CLI args.

Usage:
  1-GPU local:
    python train_ddp.py --model-path model_data/yolov4_tiny_weights_coco.pth
  2-GPU Kaggle T4x2 (DDP):
    torchrun --nproc_per_node=2 train_ddp.py --batch-size 16 --fp16
"""

import argparse
import datetime
import os
from functools import partial
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nets.yolo import MSFNet_Head
from nets.yolo_training import YOLOLoss, get_lr_scheduler, set_optimizer_lr, weights_init
from utils.callbacks import EvalCallback, LossHistory


class _SafeEvalCallback(EvalCallback):
    """Unwrap DDP/DataParallel before rank-0 evaluation so rank-0 never deadlocks waiting on other ranks."""

    def on_epoch_end(self, epoch, model_eval):
        unwrapped = model_eval.module if hasattr(model_eval, "module") else model_eval
        return super().on_epoch_end(epoch, unwrapped)
from utils.dataloader import YoloDataset, yolo_dataset_collate
from utils.utils import get_anchors, get_classes, seed_everything, show_config, worker_init_fn
from utils.utils_fit import fit_one_epoch


def parse_args():
    parser = argparse.ArgumentParser(description="Train/Eval MASFNet on ExDark (1-GPU or Multi-GPU DDP)")
    parser.add_argument(
        "--train-ann",
        type=str,
        default="E:/PythonFile/Project/LLOD-Benchmark-Model/datasets/ExDark_prepared/masfnet/train.txt",
        help="Path to MASFNet train.txt",
    )
    parser.add_argument(
        "--val-ann",
        type=str,
        default="E:/PythonFile/Project/LLOD-Benchmark-Model/datasets/ExDark_prepared/masfnet/val.txt",
        help="Path to MASFNet val.txt (or test.txt)",
    )
    parser.add_argument(
        "--test-ann",
        type=str,
        default="E:/PythonFile/Project/LLOD-Benchmark-Model/datasets/ExDark_prepared/masfnet/test.txt",
        help="Path to MASFNet test.txt (used by --auto-test)",
    )
    parser.add_argument(
        "--classes-path",
        type=str,
        default="E:/PythonFile/Project/LLOD-Benchmark-Model/datasets/ExDark_prepared/masfnet/exdark_classes.txt",
        help="Path to exdark_classes.txt",
    )
    parser.add_argument(
        "--anchors-path",
        type=str,
        default=str(ROOT / "model_data" / "yolo_anchors.txt"),
        help="Path to yolo_anchors.txt",
    )
    parser.add_argument("--model-path", type=str, default="", help="Pretrained weights (.pth) or empty for random init")
    parser.add_argument("--save-dir", type=str, default=str(ROOT / "work_dirs" / "masfnet_exdark"), help="Checkpoint & log dir")
    parser.add_argument("--input-shape", type=int, nargs=2, default=[416, 416], help="Input H W (paper=[416, 416])")
    parser.add_argument("--phi", type=int, default=0, help="Attention type phi (paper=0)")
    parser.add_argument("--epochs", type=int, default=300, help="UnFreeze_Epoch (paper=300)")
    parser.add_argument("--init-epoch", type=int, default=0, help="Start epoch")
    parser.add_argument("--freeze-epoch", type=int, default=50, help="Freeze_Epoch (paper=50)")
    parser.add_argument("--freeze-train", action="store_true", help="Enable freeze training stage (paper=False)")
    parser.add_argument("--freeze-batch-size", type=int, default=8, help="Global batch size during freeze stage")
    parser.add_argument("--batch-size", type=int, default=16, help="Global Unfreeze batch size (paper=16 -> 8/GPU on 2x T4)")
    parser.add_argument("--lr", type=float, default=1e-2, help="Init_lr (paper=1e-2)")
    parser.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adam"], help="Optimizer (paper=sgd)")
    parser.add_argument("--momentum", type=float, default=0.937, help="Momentum (paper=0.937)")
    parser.add_argument("--weight-decay", type=float, default=5e-4, help="Weight decay (paper=5e-4)")
    parser.add_argument("--lr-decay", type=str, default="cos", choices=["cos", "step"], help="LR scheduler (paper=cos)")
    parser.add_argument("--save-period", type=int, default=10, help="Save period (paper=10)")
    parser.add_argument("--eval-period", type=int, default=10, help="Eval period (paper=10)")
    parser.add_argument("--no-eval", action="store_true", help="Disable periodic mAP evaluation")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader num_workers")
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 mixed precision")
    parser.add_argument("--sync-bn", action="store_true", help="Enable SyncBatchNorm in DDP")
    parser.add_argument("--seed", type=int, default=114514, help="Random seed (paper=114514)")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate --model-path on --val-ann")
    parser.add_argument("--auto-test", action="store_true", help="Automatically evaluate best/last checkpoint on --test-ann after training")
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)

    cuda = torch.cuda.is_available()
    ngpus_per_node = torch.cuda.device_count() if cuda else 0
    distributed = "LOCAL_RANK" in os.environ and ngpus_per_node > 1

    if distributed:
        backend = "gloo" if os.name == "nt" else "nccl"
        dist.init_process_group(backend=backend)
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ.get("RANK", local_rank))
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(local_rank)
        if local_rank == 0:
            print(f"[DDP] rank={rank}, local_rank={local_rank}, gpus={ngpus_per_node}")
    else:
        local_rank = 0
        rank = 0
        device = torch.device("cuda:0" if cuda else "cpu")

    anchors_mask = [[3, 4, 5], [1, 2, 3]]
    input_shape = list(args.input_shape)
    class_names, num_classes = get_classes(args.classes_path)
    anchors, _ = get_anchors(args.anchors_path)

    model = MSFNet_Head(anchors_mask, num_classes, pretrained=False, phi=args.phi)
    weights_init(model)

    if args.model_path:
        if local_rank == 0:
            print(f"Loading weights: {args.model_path}")
        model_dict = model.state_dict()
        pretrained_dict = torch.load(args.model_path, map_location=device)
        load_key, no_load_key, temp_dict = [], [], {}
        for k, v in pretrained_dict.items():
            if k in model_dict and np.shape(model_dict[k]) == np.shape(v):
                temp_dict[k] = v
                load_key.append(k)
            else:
                no_load_key.append(k)
        model_dict.update(temp_dict)
        model.load_state_dict(model_dict)
        if local_rank == 0:
            print(f"Loaded {len(load_key)} keys, skipped {len(no_load_key)} keys.")

    os.makedirs(args.save_dir, exist_ok=True)
    with open(args.train_ann, encoding="utf-8") as f:
        train_lines = [ln for ln in f.readlines() if ln.strip()]
    with open(args.val_ann, encoding="utf-8") as f:
        val_lines = [ln for ln in f.readlines() if ln.strip()]

    if args.eval_only:
        val_stem = Path(args.val_ann).stem.lower()
        split_name = val_stem if val_stem in ("train", "val", "test") else "test"
        eval_out = str(Path(args.save_dir) / f"eval_{split_name}")
        eval_cmd = [
            sys.executable,
            str(ROOT / "eval.py"),
            "--weights", args.model_path,
            "--ann_file", args.val_ann,
            "--classes_path", args.classes_path,
            "--anchors_path", args.anchors_path,
            "--input_shape", str(args.input_shape[0]), str(args.input_shape[1]),
            "--phi", str(args.phi),
            "--split", split_name,
            "--batchSize", str(args.batch_size),
            "--output_dir", eval_out,
            "--save_json", str(Path(eval_out) / "metrics_coco.json"),
        ]
        if args.fp16:
            eval_cmd.extend(["--half", "True"])
        print("Running unified eval command:\n ", " ".join(eval_cmd))
        subprocess.run(eval_cmd, cwd=str(ROOT), check=True)
        return

    yolo_loss = YOLOLoss(anchors, num_classes, input_shape, cuda, anchors_mask)
    if local_rank == 0:
        time_str = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        log_dir = os.path.join(args.save_dir, f"loss_{time_str}")
        loss_history = LossHistory(log_dir, model, input_shape=input_shape)
    else:
        log_dir = ""
        loss_history = None

    scaler = torch.cuda.amp.GradScaler() if (args.fp16 and cuda) else None

    model_train = model.train()
    if args.sync_bn and distributed:
        model_train = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model_train)

    if cuda:
        if distributed:
            model_train = model_train.cuda(local_rank)
            model_train = torch.nn.parallel.DistributedDataParallel(
                model_train, device_ids=[local_rank], find_unused_parameters=True
            )
        else:
            model_train = model_train.cuda()
            cudnn.benchmark = True

    num_train = len(train_lines)
    num_val = len(val_lines)
    init_lr = args.lr
    min_lr = init_lr * 0.01

    if local_rank == 0:
        show_config(
            classes_path=args.classes_path, anchors_path=args.anchors_path, anchors_mask=anchors_mask,
            model_path=args.model_path, input_shape=input_shape,
            Init_Epoch=args.init_epoch, Freeze_Epoch=args.freeze_epoch, UnFreeze_Epoch=args.epochs,
            Freeze_batch_size=args.freeze_batch_size, Unfreeze_batch_size=args.batch_size,
            Freeze_Train=args.freeze_train, Init_lr=init_lr, Min_lr=min_lr,
            optimizer_type=args.optimizer, momentum=args.momentum, lr_decay_type=args.lr_decay,
            save_period=args.save_period, save_dir=args.save_dir,
            num_workers=args.num_workers, num_train=num_train, num_val=num_val,
        )

    unfreeze_flag = False
    if args.freeze_train:
        for param in model.backbone.parameters():
            param.requires_grad = False

    batch_size = args.freeze_batch_size if args.freeze_train else args.batch_size
    nbs = 64
    lr_limit_max = 1e-3 if args.optimizer == "adam" else 5e-2
    lr_limit_min = 3e-4 if args.optimizer == "adam" else 5e-4
    init_lr_fit = min(max(batch_size / nbs * init_lr, lr_limit_min), lr_limit_max)
    min_lr_fit = min(max(batch_size / nbs * min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)

    pg0, pg1, pg2 = [], [], []
    for k, v in model.named_modules():
        if hasattr(v, "bias") and isinstance(v.bias, nn.Parameter):
            pg2.append(v.bias)
        if isinstance(v, nn.BatchNorm2d) or "bn" in k:
            pg0.append(v.weight)
        elif hasattr(v, "weight") and isinstance(v.weight, nn.Parameter):
            pg1.append(v.weight)

    optimizer = {
        "adam": optim.Adam(pg0, init_lr_fit, betas=(args.momentum, 0.999)),
        "sgd": optim.SGD(pg0, init_lr_fit, momentum=args.momentum, nesterov=True),
    }[args.optimizer]
    optimizer.add_param_group({"params": pg1, "weight_decay": args.weight_decay})
    optimizer.add_param_group({"params": pg2})

    lr_scheduler_func = get_lr_scheduler(args.lr_decay, init_lr_fit, min_lr_fit, args.epochs)

    train_dataset = YoloDataset(train_lines, input_shape, num_classes, epoch_length=args.epochs, train=True)

    def make_loader(global_bs):
        if distributed:
            sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=True)
            per_gpu_bs = max(1, global_bs // ngpus_per_node)
            shuffle = False
        else:
            sampler = None
            per_gpu_bs = global_bs
            shuffle = True
        loader = DataLoader(
            train_dataset,
            shuffle=shuffle,
            batch_size=per_gpu_bs,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
            collate_fn=yolo_dataset_collate,
            sampler=sampler,
            worker_init_fn=partial(worker_init_fn, rank=rank, seed=args.seed),
        )
        return loader, sampler

    gen, train_sampler = make_loader(batch_size)
    epoch_step = max(1, num_train // batch_size)
    epoch_step_val = max(1, num_val // batch_size)

    if local_rank == 0:
        eval_callback = _SafeEvalCallback(
            model, input_shape, anchors, anchors_mask, class_names, num_classes,
            val_lines, log_dir, cuda, eval_flag=not args.no_eval, period=args.eval_period,
            map_out_path=os.path.join(args.save_dir, ".temp_map_out"),
        )
    else:
        eval_callback = None

    for epoch in range(args.init_epoch, args.epochs):
        if epoch >= args.freeze_epoch and not unfreeze_flag and args.freeze_train:
            batch_size = args.batch_size
            init_lr_fit = min(max(batch_size / nbs * init_lr, lr_limit_min), lr_limit_max)
            min_lr_fit = min(max(batch_size / nbs * min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)
            lr_scheduler_func = get_lr_scheduler(args.lr_decay, init_lr_fit, min_lr_fit, args.epochs)
            for param in model.backbone.parameters():
                param.requires_grad = True
            epoch_step = max(1, num_train // batch_size)
            epoch_step_val = max(1, num_val // batch_size)
            gen, train_sampler = make_loader(batch_size)
            unfreeze_flag = True

        gen.dataset.epoch_now = epoch
        if distributed and train_sampler is not None:
            train_sampler.set_epoch(epoch)
        set_optimizer_lr(optimizer, lr_scheduler_func, epoch)
        fit_one_epoch(
            model_train, model, yolo_loss, loss_history, eval_callback, optimizer,
            epoch, epoch_step, epoch_step_val, gen, args.epochs, cuda,
            args.fp16, scaler, args.save_period, args.save_dir, local_rank,
        )
        if distributed:
            dist.barrier()

    if args.auto_test:
        if local_rank == 0:
            best_w = os.path.join(args.save_dir, "best_epoch_weights.pth")
            last_w = os.path.join(args.save_dir, "last_epoch_weights.pth")
            test_ckpt = best_w if os.path.isfile(best_w) else last_w
            print(f"\n[Auto-Test] Evaluating {test_ckpt} on {args.test_ann}...")
            eval_out = str(Path(args.save_dir) / "eval_test")
            eval_cmd = [
                sys.executable,
                str(ROOT / "eval.py"),
                "--weights", test_ckpt,
                "--ann_file", args.test_ann,
                "--classes_path", args.classes_path,
                "--anchors_path", args.anchors_path,
                "--input_shape", str(args.input_shape[0]), str(args.input_shape[1]),
                "--phi", str(args.phi),
                "--split", "test",
                "--batchSize", str(args.batch_size),
                "--output_dir", eval_out,
                "--save_json", str(Path(eval_out) / "metrics_coco.json"),
            ]
            subprocess.run(eval_cmd, cwd=str(ROOT), check=True)
        if distributed:
            dist.barrier()


if __name__ == "__main__":
    main()
