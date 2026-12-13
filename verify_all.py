"""
Comprehensive Verification & Real CUDA Smoke Tests for LLOD-Benchmark.
Runs in the single `llod_bench` Conda environment.
"""

import json
import os
import py_compile
import subprocess
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent


def test_mmdet3_paper(paper_dir: str, cfg_rel: str):
    print(f"\n=== Testing MMDet3: {paper_dir} / {cfg_rel} ===")
    pdir = ROOT / paper_dir
    sys.path.insert(0, str(pdir))
    # Clear cached mmdet_plugin if imported from another paper
    for k in list(sys.modules.keys()):
        if k == "mmdet_plugin" or k.startswith("mmdet_plugin."):
            del sys.modules[k]

    from mmengine.config import Config
    from mmengine.logging import MessageHub
    from mmengine.runner import Runner
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules

    register_all_modules(init_default_scope=True)
    MessageHub.get_current_instance().update_info('epoch', 0)

    cfg_file = str(pdir / cfg_rel)
    assert not Config._is_lazy_import(cfg_file), f"{cfg_rel} triggered lazy_import!"
    cfg = Config.fromfile(cfg_file)
    # Disable external weight downloads and minimize workers/batch for 4GB RTX 3050 smoke test
    cfg.load_from = None
    if hasattr(cfg.model, "backbone") and "init_cfg" in cfg.model.backbone:
        cfg.model.backbone.init_cfg = None
    cfg.train_dataloader.batch_size = 2
    cfg.train_dataloader.num_workers = 0
    cfg.train_dataloader.persistent_workers = False
    cfg.val_dataloader.num_workers = 0
    cfg.val_dataloader.persistent_workers = False

    # Import custom plugin
    import importlib
    importlib.import_module("mmdet_plugin")

    # Verify train, val, and test datasets load exact counts
    ds_train = Runner.build_dataloader(cfg.train_dataloader)
    ds_val = Runner.build_dataloader(cfg.val_dataloader)
    ds_test = Runner.build_dataloader(cfg.test_dataloader)
    print(f"  Dataset lengths -> train={len(ds_train.dataset)}, val={len(ds_val.dataset)}, test={len(ds_test.dataset)}")
    assert 2990 <= len(ds_train.dataset) <= 3000, len(ds_train.dataset)
    assert len(ds_val.dataset) == 1800, len(ds_val.dataset)
    assert len(ds_test.dataset) == 2563, len(ds_test.dataset)

    if paper_dir == "4_IAT_BMVC2022":
        cfg.model.pre_encoder.init_cfg.checkpoint = (
            pdir / "IAT_high" / "IAT_mmdetection" / "LOL_pretrain.pth"
        ).as_posix()

    model = MODELS.build(cfg.model)
    # Initialize IAT pre_encoder weights if LOL_pretrain.pth exists
    if hasattr(model, "pre_encoder") and hasattr(model.pre_encoder, "init_weights"):
        if paper_dir == "4_IAT_BMVC2022":
            model.pre_encoder.init_weights()
    if hasattr(model, "bbox_head") and hasattr(model.bbox_head, "epoch"):
        model.bbox_head.epoch = 0
    model = model.cuda()
    model.train()

    batch = next(iter(ds_train))
    data = model.data_preprocessor(batch, training=True)
    losses = model(**data, mode="loss")
    parsed_losses, _ = model.parse_losses(losses)
    parsed_losses.backward()
    print(f"  [PASS] Forward+Backward OK! total_loss={parsed_losses.item():.4f}, keys={list(losses.keys())}")

    del model, losses, parsed_losses, data, batch
    torch.cuda.empty_cache()
    sys.path.remove(str(pdir))


def test_yes():
    print("\n=== Testing 5_YES_CVIU2025 ===")
    pdir = ROOT / "5_YES_CVIU2025"
    sys.path.insert(0, str(pdir))
    orig_cwd = os.getcwd()
    os.chdir(str(pdir))
    try:
        from src.core import YAMLConfig

        cfg = YAMLConfig(str(pdir / "configs" / "yes" / "yes_exdark_custom.yml"))
        # Disable PResNet pretrained download & set small batch for 4GB RTX 3050 smoke test
        cfg.yaml_cfg["PResNet"]["pretrained"] = False
        cfg.yaml_cfg["train_dataloader"]["batch_size"] = 2
        cfg.yaml_cfg["train_dataloader"]["num_workers"] = 0
        cfg.yaml_cfg["val_dataloader"]["num_workers"] = 0
        cfg.yaml_cfg["test_dataloader"]["num_workers"] = 0

        model = cfg.model.cuda()
        criterion = cfg.criterion.cuda()
        model.train()
        criterion.train()

        train_dl = cfg.train_dataloader
        val_dl = cfg.val_dataloader
        test_dl = cfg.test_dataloader
        print(f"  Dataset lengths -> train={len(train_dl.dataset)}, val={len(val_dl.dataset)}, test={len(test_dl.dataset)}")
        assert len(train_dl.dataset) == 3000
        assert len(val_dl.dataset) == 1800
        assert len(test_dl.dataset) == 2563

        samples, targets = next(iter(train_dl))
        samples = samples.cuda()
        targets = [{k: v.cuda() for k, v in t.items()} for t in targets]

        outputs = model(samples, targets)
        loss_dict = criterion(outputs, targets)
        loss = sum(loss_dict.values())
        loss.backward()
        print(f"  [PASS] Forward+Backward OK! total_loss={loss.item():.4f}")

        del model, criterion, outputs, loss_dict, loss, samples, targets
        torch.cuda.empty_cache()
    finally:
        os.chdir(orig_cwd)
        sys.path.remove(str(pdir))


def test_masfnet():
    print("\n=== Testing 6_MASFNet_TGRS2025 ===")
    pdir = ROOT / "6_MASFNet_TGRS2025"
    sys.path.insert(0, str(pdir))
    orig_cwd = os.getcwd()
    os.chdir(str(pdir))
    try:
        from torch.utils.data import DataLoader
        from nets.yolo import MSFNet_Head
        from nets.yolo_training import YOLOLoss, weights_init
        from utils.dataloader import YoloDataset, yolo_dataset_collate
        from utils.utils import get_anchors, get_classes

        cls_path = str(ROOT / "datasets" / "ExDark_prepared" / "masfnet" / "exdark_classes.txt")
        anc_path = str(pdir / "model_data" / "yolo_anchors.txt")
        train_txt = str(ROOT / "datasets" / "ExDark_prepared" / "masfnet" / "train.txt")
        val_txt = str(ROOT / "datasets" / "ExDark_prepared" / "masfnet" / "val.txt")
        test_txt = str(ROOT / "datasets" / "ExDark_prepared" / "masfnet" / "test.txt")

        with open(train_txt, encoding="utf-8") as f:
            train_lines = [ln for ln in f.readlines() if ln.strip()]
        with open(val_txt, encoding="utf-8") as f:
            val_lines = [ln for ln in f.readlines() if ln.strip()]
        with open(test_txt, encoding="utf-8") as f:
            test_lines = [ln for ln in f.readlines() if ln.strip()]
        print(f"  Dataset lengths -> train={len(train_lines)}, val={len(val_lines)}, test={len(test_lines)}")
        assert len(train_lines) == 3000
        assert len(val_lines) == 1800
        assert len(test_lines) == 2563

        _, num_classes = get_classes(cls_path)
        anchors, _ = get_anchors(anc_path)
        anchors_mask = [[3, 4, 5], [1, 2, 3]]
        input_shape = [416, 416]

        model = MSFNet_Head(anchors_mask, num_classes, pretrained=False, phi=0).cuda().train()
        weights_init(model)
        yolo_loss = YOLOLoss(anchors, num_classes, input_shape, True, anchors_mask)

        ds = YoloDataset(train_lines, input_shape, num_classes, epoch_length=300, train=True)
        dl = DataLoader(ds, batch_size=2, shuffle=True, num_workers=0, collate_fn=yolo_dataset_collate)
        images, targets = next(iter(dl))
        images = images.cuda()
        targets = [t.cuda() for t in targets]

        outputs = model(images)
        loss = sum(yolo_loss(l, outputs[l], targets) for l in range(len(outputs)))
        loss.backward()
        print(f"  [PASS] Forward+Backward OK! total_loss={loss.item():.4f}")

        del model, outputs, loss, images, targets
        torch.cuda.empty_cache()
    finally:
        os.chdir(orig_cwd)
        sys.path.remove(str(pdir))


def test_featenhancer_static():
    print("\n=== Testing 7_FeatEnHancer_ICCV2023 (Static + COCO JSON) ===")
    d2_dir = ROOT / "7_FeatEnHancer_ICCV2023" / "low-light-object-detection-detectron2"
    py_compile.compile(str(d2_dir / "train_exdark_custom.py"), doraise=True)
    with open(d2_dir / "configs" / "exdark_custom.yaml", "r", encoding="utf-8") as f:
        cfg_yaml = yaml.safe_load(f)
    assert cfg_yaml["MODEL"]["SparseRCNN"]["NUM_CLASSES"] == 12
    assert cfg_yaml["DATASETS"]["TRAIN"] == ["exdark_train"]
    assert cfg_yaml["DATASETS"]["TEST"] == ["exdark_val"]

    from pycocotools.coco import COCO
    coco_dir = ROOT / "datasets" / "ExDark_prepared" / "coco" / "annotations"
    for split, expected in [("train", 3000), ("val", 1800), ("test", 2563)]:
        coco = COCO(str(coco_dir / f"{split}.json"))
        assert len(coco.imgs) == expected, f"{split}: {len(coco.imgs)}"
        assert len(coco.cats) == 12
    print("  [PASS] train_exdark_custom.py syntax + exdark_custom.yaml + COCO JSONs OK!")


def test_launchers_help():
    print("\n=== Testing CLI --help for all train_ddp.py launchers ===")
    launchers = [
        ROOT / "1_FRBNet_NeurIPS2025" / "train_ddp.py",
        ROOT / "2_YOLA_NeurIPS2024" / "train_ddp.py",
        ROOT / "3_PE_YOLO_2023" / "train_ddp.py",
        ROOT / "4_IAT_BMVC2022" / "train_ddp.py",
        ROOT / "5_YES_CVIU2025" / "train_ddp.py",
        ROOT / "6_MASFNet_TGRS2025" / "train_ddp.py",
    ]
    for script in launchers:
        res = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, check=True)
        assert "usage:" in res.stdout.lower()
        print(f"  [PASS] {script.parent.name}/train_ddp.py --help")


if __name__ == "__main__":
    test_mmdet3_paper("1_FRBNet_NeurIPS2025", "configs_exdark/yolov3_frbnet_exdark.py")
    test_mmdet3_paper("1_FRBNet_NeurIPS2025", "configs_exdark/tood_frbnet_exdark.py")
    test_mmdet3_paper("2_YOLA_NeurIPS2024", "configs_exdark/yolov3_yola_exdark.py")
    test_mmdet3_paper("2_YOLA_NeurIPS2024", "configs_exdark/tood_yola_exdark.py")
    test_mmdet3_paper("3_PE_YOLO_2023", "configs_exdark/yolov3_pe_exdark.py")
    test_mmdet3_paper("4_IAT_BMVC2022", "configs_exdark/yolov3_iat_exdark.py")
    test_yes()
    test_masfnet()
    test_featenhancer_static()
    test_launchers_help()
    print("\nALL SMOKE TESTS PASSED SUCCESSFULLY!")
