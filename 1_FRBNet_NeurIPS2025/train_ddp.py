"""
Unified 1-GPU & 2-GPU (Kaggle T4x2 DDP) Training / Testing Launcher for FRBNet (NeurIPS 2025).
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHARED_MMDET = ROOT.parent / "shared_mmdetection"

CONFIG_MAP = {
    "yolov3": ROOT / "configs_exdark" / "yolov3_frbnet_exdark.py",
    "tood": ROOT / "configs_exdark" / "tood_frbnet_exdark.py",
}


def main():
    parser = argparse.ArgumentParser(description="Train/Test FRBNet on ExDark (1-GPU or Multi-GPU DDP)")
    parser.add_argument("--config", type=str, default="yolov3", choices=["yolov3", "tood"], help="Detector variant")
    parser.add_argument("--gpus", type=int, default=1, help="Number of GPUs (use 2 on Kaggle T4x2)")
    parser.add_argument("--batch-size", type=int, default=None, help="Per-GPU batch size override")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader num_workers override")
    parser.add_argument("--epochs", type=int, default=None, help="Max epochs override")
    parser.add_argument(
        "--img-root",
        type=str,
        default="E:/PythonFile/Project/Low-Light-Object-Detection/dataset/ExDark/images",
        help="Path to ExDark images directory containing train/, val/, test/",
    )
    parser.add_argument(
        "--ann-root",
        type=str,
        default="E:/PythonFile/Project/LLOD-Benchmark-Model/datasets/ExDark_prepared/voc",
        help="Path to prepared VOC annotations directory",
    )
    parser.add_argument("--work-dir", type=str, default="", help="Output directory for logs & checkpoints")
    parser.add_argument("--amp", action="store_true", help="Enable Automatic Mixed Precision")
    parser.add_argument("--auto-scale-lr", action="store_true", help="Auto-scale LR by total batch size")
    parser.add_argument("--resume", type=str, default="", help="Checkpoint path to resume from (or 'auto')")
    parser.add_argument("--test-only", type=str, default="", help="Path to checkpoint for evaluation on test set")
    parser.add_argument("--auto-test", action="store_true", help="Automatically evaluate best/last checkpoint on test set after training")
    parser.add_argument("--master-port", type=int, default=29501, help="DDP master port")
    args = parser.parse_args()

    cfg_path = CONFIG_MAP[args.config]
    work_dir = args.work_dir or str(ROOT / "work_dirs" / f"{args.config}_frbnet_exdark")

    img_root_posix = Path(args.img_root).as_posix()
    ann_root_posix = Path(args.ann_root).as_posix()

    env = os.environ.copy()
    env["EXDARK_IMG_ROOT"] = img_root_posix
    env["EXDARK_ANN_ROOT"] = ann_root_posix
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(SHARED_MMDET), env.get("PYTHONPATH", "")])
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "1")
    env["MKL_NUM_THREADS"] = env.get("MKL_NUM_THREADS", "1")
    env["PYTORCH_CUDA_ALLOC_CONF"] = env.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["MPLBACKEND"] = "Agg"

    cfg_options = [
        f"train_dataloader.dataset.data_root={ann_root_posix}",
        f"val_dataloader.dataset.data_root={ann_root_posix}",
        f"test_dataloader.dataset.data_root={ann_root_posix}",
        f"train_dataloader.dataset.data_prefix.img_path={img_root_posix}",
        f"val_dataloader.dataset.data_prefix.img_path={img_root_posix}",
        f"test_dataloader.dataset.data_prefix.img_path={img_root_posix}",
    ]
    if os.name == "nt":
        cfg_options.extend([
            "env_cfg.mp_cfg.mp_start_method=spawn",
            "env_cfg.dist_cfg.backend=gloo",
        ])
    if args.batch_size is not None:
        cfg_options.append(f"train_dataloader.batch_size={args.batch_size}")
    if args.num_workers is not None:
        cfg_options.append(f"train_dataloader.num_workers={args.num_workers}")
        cfg_options.append(f"val_dataloader.num_workers={args.num_workers}")
        cfg_options.append(f"test_dataloader.num_workers={args.num_workers}")
        if args.num_workers == 0:
            cfg_options.append("train_dataloader.persistent_workers=False")
            cfg_options.append("val_dataloader.persistent_workers=False")
            cfg_options.append("test_dataloader.persistent_workers=False")
    if args.epochs is not None:
        cfg_options.append(f"train_cfg.max_epochs={args.epochs}")

    if args.test_only:
        eval_cmd = [
            sys.executable,
            str(ROOT / "eval.py"),
            "--weights", args.test_only,
            "--config", args.config,
            "--img_root", args.img_root,
            "--ann_root", args.ann_root,
            "--split", "test",
            "--output_dir", str(Path(work_dir) / "eval_test"),
            "--save_json", str(Path(work_dir) / "eval_test" / "metrics_coco.json"),
        ]
        if args.batch_size is not None:
            eval_cmd.extend(["--batchSize", str(args.batch_size)])
        if args.num_workers is not None:
            eval_cmd.extend(["--threads", str(args.num_workers)])
        if args.amp:
            eval_cmd.extend(["--half", "True"])
        print("Running unified eval command:\n ", " ".join(eval_cmd))
        subprocess.run(eval_cmd, cwd=str(ROOT), env=env, check=True)
        return

    tool_script = str(SHARED_MMDET / "tools" / "train.py")
    cmd_tail = [tool_script, str(cfg_path), "--work-dir", work_dir]
    if args.amp:
        cmd_tail.append("--amp")
    if args.auto_scale_lr:
        cmd_tail.append("--auto-scale-lr")
    if args.resume:
        cmd_tail.extend(["--resume", args.resume])

    if cfg_options:
        cmd_tail.extend(["--cfg-options", *cfg_options])

    if args.gpus > 1:
        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            f"--nproc_per_node={args.gpus}",
            f"--master_port={args.master_port}",
            *cmd_tail,
            "--launcher", "pytorch",
        ]
    else:
        cmd = [sys.executable, *cmd_tail]

    print("Running command:\n ", " ".join(cmd))
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)

    if args.auto_test and not args.test_only:
        wd = Path(work_dir)
        best_ckpts = sorted(wd.glob("best_*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
        ckpt = str(best_ckpts[0]) if best_ckpts else ""
        if not ckpt and (wd / "last_checkpoint").is_file():
            ckpt = (wd / "last_checkpoint").read_text(encoding="utf-8").strip()
        if not ckpt:
            ep_ckpts = sorted(wd.glob("epoch_*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
            ckpt = str(ep_ckpts[0]) if ep_ckpts else ""
        if not ckpt:
            raise FileNotFoundError(f"No checkpoint found in {wd} for --auto-test")

        test_cmd = [
            sys.executable,
            str(ROOT / "eval.py"),
            "--weights", ckpt,
            "--config", args.config,
            "--img_root", args.img_root,
            "--ann_root", args.ann_root,
            "--split", "test",
            "--output_dir", str(wd / "eval_test"),
            "--save_json", str(wd / "eval_test" / "metrics_coco.json"),
        ]
        if args.batch_size is not None:
            test_cmd.extend(["--batchSize", str(args.batch_size)])
        if args.num_workers is not None:
            test_cmd.extend(["--threads", str(args.num_workers)])
        print(f"\n[Auto-Test] Evaluating checkpoint: {ckpt}\n ", " ".join(test_cmd))
        subprocess.run(test_cmd, cwd=str(ROOT), env=env, check=True)


if __name__ == "__main__":
    main()
