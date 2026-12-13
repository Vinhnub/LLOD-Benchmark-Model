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
Optimized with ThreadPoolExecutor, direct XML formatting, and single-pass label indexing.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Set, Tuple
from xml.sax.saxutils import escape

from PIL import Image

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(it, **kwargs):
        return it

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


def format_voc_xml(
    folder: str,
    filename: str,
    img_w: int,
    img_h: int,
    boxes: List[Tuple[int, int, int, int, int]],
) -> str:
    parts = [
        "<annotation>",
        f"  <folder>{escape(folder)}</folder>",
        f"  <filename>{escape(filename)}</filename>",
        "  <size>",
        f"    <width>{img_w}</width>",
        f"    <height>{img_h}</height>",
        "    <depth>3</depth>",
        "  </size>",
        "  <segmented>0</segmented>",
    ]
    for x1, y1, x2, y2, cls_id in boxes:
        parts.extend(
            [
                "  <object>",
                f"    <name>{EXDARK_CLASSES[cls_id]}</name>",
                "    <pose>Unspecified</pose>",
                "    <truncated>0</truncated>",
                "    <difficult>0</difficult>",
                "    <bndbox>",
                f"      <xmin>{max(1, x1)}</xmin>",
                f"      <ymin>{max(1, y1)}</ymin>",
                f"      <xmax>{max(2, x2)}</xmax>",
                f"      <ymax>{max(2, y2)}</ymax>",
                "    </bndbox>",
                "  </object>",
            ]
        )
    parts.append("</annotation>\n")
    return "\n".join(parts)


def index_label_dir(label_dir: Path) -> Dict[str, Path]:
    """Scan a label directory once to avoid per-image stat() syscalls."""
    if not label_dir.is_dir():
        return {}
    return {p.stem: p for p in label_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"}


def process_split(
    src_root: Path,
    dst_root: Path,
    split: str,
    formats: Set[str],
    workers: int = 16,
    masfnet_img_prefix: Optional[str] = None,
) -> Dict[str, int]:
    img_dir = src_root / "images" / split
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Missing image directory: {img_dir}")

    img_files = sorted(
        [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS],
        key=lambda p: p.name,
    )

    raw_index = index_label_dir(src_root / "labels_raw" / split)
    yolo_index = index_label_dir(src_root / "labels" / split)

    write_voc = "voc" in formats
    write_coco = "coco" in formats
    write_masfnet = "masfnet" in formats

    xml_split_dir = dst_root / "voc" / "Annotations" / split
    if write_voc:
        xml_split_dir.mkdir(parents=True, exist_ok=True)

    prefix_resolved = masfnet_img_prefix.rstrip("/") if masfnet_img_prefix else None

    def _handle_one(img_path: Path):
        with Image.open(img_path) as im:
            img_w, img_h = im.size

        stem = img_path.stem
        if stem in raw_index:
            boxes = parse_raw_bbgt(raw_index[stem], img_w, img_h)
        elif stem in yolo_index:
            boxes = parse_yolo_txt(yolo_index[stem], img_w, img_h)
        else:
            boxes = []

        rel_img = f"{split}/{img_path.name}"
        if write_voc:
            xml_content = format_voc_xml(split, rel_img, img_w, img_h, boxes)
            with open(xml_split_dir / f"{stem}.xml", "w", encoding="utf-8") as f:
                f.write(xml_content)

        masf_line = ""
        if write_masfnet:
            m_img_path = f"{prefix_resolved}/{split}/{img_path.name}" if prefix_resolved else img_path.resolve().as_posix()
            if boxes:
                box_strs = " ".join(f"{x1},{y1},{x2},{y2},{cls_id}" for x1, y1, x2, y2, cls_id in boxes)
                masf_line = f"{m_img_path} {box_strs}"
            else:
                masf_line = m_img_path

        return img_path.name, rel_img, img_w, img_h, boxes, masf_line

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(
                tqdm(
                    ex.map(_handle_one, img_files, chunksize=32),
                    total=len(img_files),
                    desc=f"Converting {split}",
                    unit="img",
                )
            )
    else:
        results = [_handle_one(p) for p in tqdm(img_files, desc=f"Converting {split}", unit="img")]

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

    for img_id, (fname, rel_img, img_w, img_h, boxes, masf_line) in enumerate(results, start=1):
        if not boxes:
            empty_images += 1
        total_boxes += len(boxes)

        if write_voc:
            voc_ids.append(rel_img)
        if write_masfnet:
            masfnet_lines.append(masf_line)
        if write_coco:
            coco_dict["images"].append(
                {
                    "id": img_id,
                    "file_name": fname,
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

    if write_voc:
        voc_txt = dst_root / "voc" / f"{split}.txt"
        voc_txt.parent.mkdir(parents=True, exist_ok=True)
        with open(voc_txt, "w", encoding="utf-8") as f:
            f.write("\n".join(voc_ids) + "\n")

    if write_coco:
        coco_json = dst_root / "coco" / "annotations" / f"{split}.json"
        coco_json.parent.mkdir(parents=True, exist_ok=True)
        with open(coco_json, "w", encoding="utf-8") as f:
            json.dump(coco_dict, f)

    if write_masfnet:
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
        "--formats",
        type=str,
        default="voc,coco,masfnet",
        help="Comma-separated formats to generate: voc,coco,masfnet (default: all)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Number of I/O threads for parallel conversion (default: 16)",
    )
    parser.add_argument(
        "--masfnet-img-prefix",
        type=str,
        default="",
        help="Optional override prefix for image paths in masfnet/*.txt (defaults to resolved <src>/images)",
    )
    args = parser.parse_args()

    formats = {x.strip().lower() for x in args.formats.split(",") if x.strip()}
    valid_formats = {"voc", "coco", "masfnet"}
    invalid = formats - valid_formats
    if invalid:
        raise ValueError(f"Unsupported formats: {invalid}. Valid options: {valid_formats}")

    src_root = Path(args.src)
    dst_root = Path(args.dst)
    dst_root.mkdir(parents=True, exist_ok=True)

    if "masfnet" in formats:
        cls_file = dst_root / "masfnet" / "exdark_classes.txt"
        cls_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cls_file, "w", encoding="utf-8") as f:
            f.write("\n".join(EXDARK_CLASSES) + "\n")

    t0 = time.perf_counter()
    print(f"Source ExDark : {src_root}")
    print(f"Prepared Output: {dst_root} (formats={sorted(formats)}, workers={args.workers})")
    for split in ("train", "val", "test"):
        stats = process_split(
            src_root,
            dst_root,
            split,
            formats=formats,
            workers=args.workers,
            masfnet_img_prefix=args.masfnet_img_prefix or None,
        )
        print(
            f"  [{split:5s}] images={stats['images']}, boxes={stats['boxes']}, empty={stats['empty_images']}"
        )
    print(f"Done preparing ExDark annotations in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
