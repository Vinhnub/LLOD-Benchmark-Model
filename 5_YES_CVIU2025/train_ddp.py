"""
Unified 1-GPU & 2-GPU (Kaggle T4x2 DDP) Training / Testing Launcher for YES (CVIU 2025).
Generates a runtime YAML overriding dataset paths, batch size, epochs, and output_dir without editing repo files.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Train/Test YES (RT-DETR) on ExDark (1-GPU or Multi-GPU DDP)")
    parser.add_argument("--gpus", type=int, default=1, help="Number of GPUs (use 2 on Kaggle T4x2)")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-GPU train batch size (4/GPU x 2 GPUs = 8 total)")
    parser.add_argument("--val-batch-size", type=int, default=8, help="Per-GPU val/test batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader num_workers")
    parser.add_argument("--epochs", type=int, default=48, help="Total training epochs (paper=48)")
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
        help="Path to prepared COCO annotations directory containing train.json, val.json, test.json",
    )
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "work_dirs" / "yes_exdark"), help="Output directory")
    parser.add_argument("--tuning", type=str, default="", help="Pretrained RT-DETR weights path (.pth) for fine-tuning")
    parser.add_argument("--resume", type=str, default="", help="Checkpoint path to resume from")
    parser.add_argument("--test-only", action="store_true", help="Run evaluation only on test set")
    parser.add_argument("--auto-test", action="store_true", help="Automatically run final test evaluation on best/latest checkpoint after training")
    parser.add_argument("--amp", action="store_true", help="Enable AMP")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--master-port", type=int, default=29505, help="DDP master port")
    args = parser.parse_args()

    img_root = Path(args.img_root).as_posix().rstrip("/")
    ann_root = Path(args.ann_root).as_posix().rstrip("/")
    out_dir = Path(args.output_dir).as_posix()
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # Generate runtime config overriding paths & batch sizes cleanly
    runtime_cfg = {
        "__include__": [
            str((ROOT / "configs" / "yes" / "yes_exdark_custom.yml").as_posix()),
        ],
        "output_dir": out_dir,
        "epoches": args.epochs,
        "train_dataloader": {
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "dataset": {
                "img_folder": f"{img_root}/train",
                "ann_file": f"{ann_root}/train.json",
            },
        },
        "val_dataloader": {
            "batch_size": args.val_batch_size,
            "num_workers": args.num_workers,
            "dataset": {
                "img_folder": f"{img_root}/val",
                "ann_file": f"{ann_root}/val.json",
            },
        },
        "test_dataloader": {
            "batch_size": args.val_batch_size,
            "num_workers": args.num_workers,
            "dataset": {
                "img_folder": f"{img_root}/test",
                "ann_file": f"{ann_root}/test.json",
            },
        },
    }

    runtime_cfg_path = Path(out_dir) / "runtime_yes_exdark.yml"
    with open(runtime_cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(runtime_cfg, f, sort_keys=False)

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "1")
    env["MKL_NUM_THREADS"] = env.get("MKL_NUM_THREADS", "1")
    env["PYTORCH_CUDA_ALLOC_CONF"] = env.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["MPLBACKEND"] = "Agg"

    if args.test_only:
        out_path = Path(out_dir)
        ckpt = args.resume
        if not ckpt:
            ckpt = str(out_path / "best.pth" if (out_path / "best.pth").is_file() else out_path / "checkpoint.pth")
        threads = 0 if os.name == "nt" else args.num_workers
        eval_cmd = [
            sys.executable,
            str(ROOT / "eval.py"),
            "--weights", ckpt,
            "--config", str(ROOT / "configs" / "yes" / "yes_exdark_custom.yml"),
            "--img_root", args.img_root,
            "--ann_root", args.ann_root,
            "--split", "test",
            "--batchSize", str(args.val_batch_size),
            "--threads", str(threads),
            "--output_dir", str(out_path / "eval_test"),
            "--save_json", str(out_path / "eval_test" / "metrics_coco.json"),
        ]
        if args.amp:
            eval_cmd.extend(["--half", "True"])
        print("Running unified eval command:\n ", " ".join(eval_cmd))
        subprocess.run(eval_cmd, cwd=str(ROOT), env=env, check=True)
        return

    cmd_tail = [str(ROOT / "tools" / "train.py"), "-c", str(runtime_cfg_path), "--seed", str(args.seed)]
    if args.tuning:
        cmd_tail.extend(["-t", args.tuning])
    if args.resume:
        cmd_tail.extend(["-r", args.resume])
    if args.amp:
        cmd_tail.append("--amp")

    if args.gpus > 1:
        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            f"--nproc_per_node={args.gpus}",
            f"--master_port={args.master_port}",
            *cmd_tail,
        ]
    else:
        cmd = [sys.executable, *cmd_tail]

    print("Running command:\n ", " ".join(cmd))
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)

    if args.auto_test and not args.test_only:
        out_path = Path(out_dir)
        ckpt = out_path / "best.pth" if (out_path / "best.pth").is_file() else out_path / "checkpoint.pth"
        if not ckpt.is_file():
            raise FileNotFoundError(f"No checkpoint found in {out_path} for --auto-test")
        threads = 0 if os.name == "nt" else args.num_workers
        test_cmd = [
            sys.executable,
            str(ROOT / "eval.py"),
            "--weights", str(ckpt),
            "--config", str(ROOT / "configs" / "yes" / "yes_exdark_custom.yml"),
            "--img_root", args.img_root,
            "--ann_root", args.ann_root,
            "--split", "test",
            "--batchSize", str(args.val_batch_size),
            "--threads", str(threads),
            "--output_dir", str(out_path / "eval_test"),
            "--save_json", str(out_path / "eval_test" / "metrics_coco.json"),
        ]
        print(f"\n[Auto-Test] Evaluating checkpoint: {ckpt}\n ", " ".join(test_cmd))
        subprocess.run(test_cmd, cwd=str(ROOT), env=env, check=True)


if __name__ == "__main__":
    main()
