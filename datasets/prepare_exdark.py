"""
Convert user's ExDark split (images/{train,val,test}, labels_raw/{train,val,test}, labels/{train,val,test})
into zero-copy annotation files for all 7 LLOD-Benchmark-Model papers:
  1. VOC XML + split txts  -> voc/Annotations/{train,val,test}/*.xml & voc/{train,val,test}.txt
     (Used by FRBNet, YOLA, PE-YOLO, IAT)
  2. COCO JSON             -> coco/annotations/{train,val,test}.json
     (Used by YES, FeatEnHancer)
  3. MASFNet txt + classes -> masfnet/{train,val,test}.txt & masfnet/exdark_classes.txt
     (Used by MASFNet)

Images are NEVER copied; annotations reference the original images directory.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET
from xml.dom import minidom

from PIL import Image

EXDARK_CLASSES: Tuple[str, ...] = (
    "Bicycle",
    "Boat",
    "Bottle",
    "Bus",
    "Car",
    "Cat",
    "Chair",
    "Cup",
    "Dog",
    "Motorbike",
    "People",
    "Table",
)
CLASS_TO_ID: Dict[str, int] = {name.lower(): idx for idx, name in enumerate(EXDARK_CLASSES)}
CLASS_CANONICAL: Dict[str, str] = {name.lower(): name for name in EXDARK_CLASSES}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_raw_bbgt(
    label_path: Path, img_w: int, img_h: int
) -> List[Tuple[int, int, int, int, int]]:
    """Parse ExDark bbGt raw file: `ClassName x y w h ...` -> list of (x1, y1, x2, y2, cls_id)."""
    boxes: List[Tuple[int, int, int, int, int]] = []
    with open(label_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            cls_key = parts[0].lower()
            if cls_key not in CLASS_TO_ID:
                continue
            try:
                x = float(parts[1])
                y = float(parts[2])
                w = float(parts[3])
                h = float(parts[4])
            except ValueError:
                continue
            x1 = max(0, min(img_w - 1, int(round(x))))
            y1 = max(0, min(img_h - 1, int(round(y))))
            x2 = max(0, min(img_w, int(round(x + w))))
            y2 = max(0, min(img_h, int(round(y + h))))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append((x1, y1, x2, y2, CLASS_TO_ID[cls_key]))
    return boxes


def parse_yolo_txt(
    label_path: Path, img_w: int, img_h: int
) -> List[Tuple[int, int, int, int, int]]:
    """Fallback parser for normalized YOLO format: `cls_id xc yc w h`."""
    boxes: List[Tuple[int, int, int, int, int]] = []
    with open(label_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                cls_id = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:])
            except ValueError:
                continue
            if not (0 <= cls_id < len(EXDARK_CLASSES)):
                continue
            x1 = max(0, min(img_w - 1, int(round((xc - bw / 2.0) * img_w))))
            y1 = max(0, min(img_h - 1, int(round((yc - bh / 2.0) * img_h))))
            x2 = max(0, min(img_w, int(round((xc + bw / 2.0) * img_w))))
            y2 = max(0, min(img_h, int(round((yc + bh / 2.0) * img_h))))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append((x1, y1, x2, y2, cls_id))
    return boxes


def write_voc_xml(
    xml_path: Path,
    folder: str,
    filename: str,
    img_w: int,
    img_h: int,
    boxes: List[Tuple[int, int, int, int, int]],
) -> None:
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = folder
    ET.SubElement(root, "filename").text = filename

    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(img_w)
    ET.SubElement(size, "height").text = str(img_h)
    ET.SubElement(size, "depth").text = "3"

    ET.SubElement(root, "segmented").text = "0"

    for x1, y1, x2, y2, cls_id in boxes:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = EXDARK_CLASSES[cls_id]
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "0"
        ET.SubElement(obj, "difficult").text = "0"
        bndbox = ET.SubElement(obj, "bndbox")
        # VOC XML uses 1-based inclusive coordinates; MMDet XMLDataset subtracts 1 if bbox_offset=0/1 depending on settings,
        # clamp xmin/ymin >= 1 if 0 only if needed, or standard [max(1, x1), max(1, y1), x2, y2] -> Wait:
        # In MMDet XMLDataset, xmin, ymin are parsed directly and subtracted by 1 if >0? Let's keep exact pixel >= 1 for VOC!
        ET.SubElement(bndbox, "xmin").text = str(max(1, x1))
        ET.SubElement(bndbox, "ymin").text = str(max(1, y1))
        ET.SubElement(bndbox, "xmax").text = str(max(2, x2))
        ET.SubElement(bndbox, "ymax").text = str(max(2, y2))

    xml_str = minidom.parseString(ET.tostring(root)).toprettyxml(indent="  ")
    # Strip xml declaration line for clean standard VOC XML
    lines = [ln for ln in xml_str.splitlines() if not ln.startswith("<?xml")]
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(xml_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def find_label_for_image(
    src_root: Path, split: str, stem: str
) -> Tuple[Optional[Path], str]:
    raw_dir = src_root / "labels_raw" / split
    yolo_dir = src_root / "labels" / split
    # Prefer raw bbGt label (also check exact stem or stem with image ext in case of e.g. .png.txt)
    for cand in [raw_dir / f"{stem}.txt"]:
        if cand.is_file():
            return cand, "raw"
    for cand in [yolo_dir / f"{stem}.txt"]:
        if cand.is_file():
            return cand, "yolo"
    return None, "none"


def process_split(
    src_root: Path,
    dst_root: Path,
    split: str,
    masfnet_img_prefix: Optional[str] = None,
) -> Dict[str, int]:
    img_dir = src_root / "images" / split
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Missing image directory: {img_dir}")

    img_files = sorted(
        [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS],
        key=lambda p: p.name,
    )

    voc_ids: List[str] = []
    masfnet_lines: List[str] = []

    coco_dict = {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": idx, "name": name, "supercategory": "object"}
            for idx, name in enumerate(EXDARK_CLASSES)
        ],
    }

    ann_id = 1
    total_boxes = 0
    empty_images = 0

    for img_id, img_path in enumerate(img_files, start=1):
        with Image.open(img_path) as im:
            img_w, img_h = im.size

        lbl_path, fmt = find_label_for_image(src_root, split, img_path.stem)
        if fmt == "raw" and lbl_path is not None:
            boxes = parse_raw_bbgt(lbl_path, img_w, img_h)
        elif fmt == "yolo" and lbl_path is not None:
            boxes = parse_yolo_txt(lbl_path, img_w, img_h)
        else:
            boxes = []

        if not boxes:
            empty_images += 1

        total_boxes += len(boxes)

        # 1. VOC XML + split list
        rel_img = f"{split}/{img_path.name}"
        voc_ids.append(rel_img)
        xml_out = dst_root / "voc" / "Annotations" / split / f"{img_path.stem}.xml"
        write_voc_xml(xml_out, split, rel_img, img_w, img_h, boxes)

        # 2. COCO JSON (file_name = basename so img_folder can point to <src>/images/<split>)
        coco_dict["images"].append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": img_w,
                "height": img_h,
            }
        )
        for x1, y1, x2, y2, cls_id in boxes:
            bw = float(x2 - x1)
            bh = float(y2 - y1)
            coco_dict["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls_id,
                    "bbox": [float(x1), float(y1), bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                    "segmentation": [],
                }
            )
            ann_id += 1

        # 3. MASFNet format: "<img_path> x1,y1,x2,y2,cls_id ..."
        if masfnet_img_prefix:
            m_img_path = f"{masfnet_img_prefix.rstrip('/')}/{split}/{img_path.name}"
        else:
            m_img_path = img_path.resolve().as_posix()
        box_strs = [f"{x1},{y1},{x2},{y2},{cls_id}" for x1, y1, x2, y2, cls_id in boxes]
        if box_strs:
            masfnet_lines.append(f"{m_img_path} " + " ".join(box_strs))
        else:
            masfnet_lines.append(m_img_path)

    # Write VOC split txt
    voc_txt = dst_root / "voc" / f"{split}.txt"
    voc_txt.parent.mkdir(parents=True, exist_ok=True)
    with open(voc_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(voc_ids) + "\n")

    # Write COCO JSON
    coco_json = dst_root / "coco" / "annotations" / f"{split}.json"
    coco_json.parent.mkdir(parents=True, exist_ok=True)
    with open(coco_json, "w", encoding="utf-8") as f:
        json.dump(coco_dict, f)

    # Write MASFNet txt
    masfnet_txt = dst_root / "masfnet" / f"{split}.txt"
    masfnet_txt.parent.mkdir(parents=True, exist_ok=True)
    with open(masfnet_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(masfnet_lines) + "\n")

    return {
        "images": len(img_files),
        "boxes": total_boxes,
        "empty_images": empty_images,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Convert user's ExDark split into VOC, COCO, and MASFNet formats (zero image copy)."
    )
    parser.add_argument(
        "--src",
        type=str,
        default=r"E:\PythonFile\Project\Low-Light-Object-Detection\dataset\ExDark",
        help="Path to source ExDark dataset containing images/, labels/, labels_raw/",
    )
    parser.add_argument(
        "--dst",
        type=str,
        default=r"E:\PythonFile\Project\LLOD-Benchmark-Model\datasets\ExDark_prepared",
        help="Output directory for prepared VOC/COCO/MASFNet annotations",
    )
    parser.add_argument(
        "--masfnet-img-prefix",
        type=str,
        default="",
        help="Optional override prefix for image paths in masfnet/*.txt (defaults to resolved <src>/images)",
    )
    args = parser.parse_args()

    src_root = Path(args.src)
    dst_root = Path(args.dst)
    dst_root.mkdir(parents=True, exist_ok=True)

    # Write MASFNet classes file
    cls_file = dst_root / "masfnet" / "exdark_classes.txt"
    cls_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cls_file, "w", encoding="utf-8") as f:
        f.write("\n".join(EXDARK_CLASSES) + "\n")

    print(f"Source ExDark : {src_root}")
    print(f"Prepared Output: {dst_root}")
    for split in ("train", "val", "test"):
        stats = process_split(
            src_root,
            dst_root,
            split,
            masfnet_img_prefix=args.masfnet_img_prefix or None,
        )
        print(
            f"  [{split:5s}] images={stats['images']}, boxes={stats['boxes']}, empty={stats['empty_images']}"
        )
    print("Done preparing ExDark annotations.")


if __name__ == "__main__":
    main()
