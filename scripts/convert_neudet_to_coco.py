#!/usr/bin/env python3
"""NEU-DET 数据集转 COCO det 格式并按类别分层划分 train/val/test。

NEU-DET 目录结构（Kaggle 常见镜像）：
    <src>/IMAGES/*.jpg        （或 images/）
    <src>/ANNOTATIONS/*.xml   （或 annotations/，PASCAL VOC 格式）

输出：
    <dst>/images/<filename>.jpg
    <dst>/annotations/{train,val,test}.json   COCO det
    <dst>/split_manifest.csv                  划分清单（可复现）

划分规则（AGENTS.md §4.3）：按类别前缀（文件名 <class>_<n>.jpg）分层、
固定随机种子 7:2:1。仅依赖标准库。

用法：
    python scripts/convert_neudet_to_coco.py --src data/raw/neu-det --dst data/processed/neu-det-coco
"""
import argparse
import csv
import json
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

CLASSES = [
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches",
]
RATIOS = (0.7, 0.2, 0.1)


def find_dir(root: Path, candidates: list[str]) -> Path:
    for name in candidates:
        p = root / name
        if p.is_dir():
            return p
    raise FileNotFoundError(f"在 {root} 下未找到 {candidates} 中的任何一个目录")


def parse_voc_xml(xml_path: Path) -> dict:
    root = ET.parse(xml_path).getroot()
    filename = root.findtext("filename") or xml_path.stem
    size = root.find("size")
    width = int(size.findtext("width", "0"))
    height = int(size.findtext("height", "0"))
    objects = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower().replace(" ", "_")
        box = obj.find("bndbox")
        objects.append({
            "label": name,
            "xmin": float(box.findtext("xmin")),
            "ymin": float(box.findtext("ymin")),
            "xmax": float(box.findtext("xmax")),
            "ymax": float(box.findtext("ymax")),
        })
    return {"filename": filename, "width": width, "height": height, "objects": objects}


def stratified_split(records: list[dict], seed: int) -> dict[str, list[dict]]:
    """按文件名类别前缀分层划分。"""
    by_class: dict[str, list[dict]] = {}
    for r in records:
        cls = Path(r["filename"]).stem.rsplit("_", 1)[0].lower()
        by_class.setdefault(cls, []).append(r)

    splits = {"train": [], "val": [], "test": []}
    rng = random.Random(seed)
    for cls, items in by_class.items():
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * RATIOS[0])
        n_val = int(n * RATIOS[1])
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train:n_train + n_val])
        splits["test"].extend(items[n_train + n_val:])
    return splits


def build_coco(records: list[dict]) -> dict:
    categories = [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]
    cat_map = {c: i + 1 for i, c in enumerate(CLASSES)}
    images, annotations = [], []
    ann_id = 1
    for img_id, rec in enumerate(records, start=1):
        images.append({
            "id": img_id,
            "file_name": rec["filename"],
            "width": rec["width"],
            "height": rec["height"],
        })
        for obj in rec["objects"]:
            label = obj["label"]
            if label not in cat_map:
                print(f"  [警告] 未知类别 '{label}'，跳过：{rec['filename']}")
                continue
            x, y = obj["xmin"], obj["ymin"]
            w, h = obj["xmax"] - x, obj["ymax"] - y
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_map[label],
                "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                "area": round(w * h, 2),
                "iscrowd": 0,
            })
            ann_id += 1
    return {"images": images, "annotations": annotations, "categories": categories}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="NEU-DET 原始目录")
    ap.add_argument("--dst", required=True, type=Path, help="COCO 输出目录")
    ap.add_argument("--seed", type=int, default=42, help="划分随机种子（固定可复现）")
    args = ap.parse_args()

    img_dir = find_dir(args.src, ["IMAGES", "images", "image"])
    ann_dir = find_dir(args.src, ["ANNOTATIONS", "annotations", "annotation"])

    records = []
    for xml_path in sorted(ann_dir.glob("*.xml")):
        rec = parse_voc_xml(xml_path)
        if not (img_dir / rec["filename"]).exists():
            print(f"  [跳过] 图片不存在: {rec['filename']}")
            continue
        records.append(rec)
    if not records:
        raise SystemExit(f"未在 {ann_dir} 解析到任何标注")
    print(f"解析到 {len(records)} 张带标注图片")

    splits = stratified_split(records, args.seed)
    for k, v in splits.items():
        print(f"  {k}: {len(v)} 张")

    (args.dst / "images").mkdir(parents=True, exist_ok=True)
    (args.dst / "annotations").mkdir(parents=True, exist_ok=True)

    manifest = []
    for split, recs in splits.items():
        for rec in recs:
            src_img = img_dir / rec["filename"]
            shutil.copy2(src_img, args.dst / "images" / rec["filename"])
            manifest.append({"split": split, "filename": rec["filename"]})
        coco = build_coco(recs)
        out = args.dst / "annotations" / f"{split}.json"
        out.write_text(json.dumps(coco, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"写出 {out}（{len(coco['annotations'])} 个框）")

    manifest_path = args.dst / "split_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "filename"])
        writer.writeheader()
        writer.writerows(manifest)
    print(f"划分清单: {manifest_path}")


if __name__ == "__main__":
    main()