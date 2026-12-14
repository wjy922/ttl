# -*- coding: utf-8 -*-
"""VOC(xml) → YOLO(txt) 数据转换，并按官方 ImageSets 划分 train/val/test。

用法：
    python -m src.data.voc2yolo                 # 生成 datasets/yolo_head（单类 head）
    python -m src.data.voc2yolo --max-side 1280 # 限制长边（默认不缩放）

说明：
    * SCUT_HEAD 的标注类别只有 person（指头部），因此单类数据集类别名为 head。
    * 框坐标做合法性裁剪（越界、宽高 <2px 的框丢弃），避免训练时出现异常样本。
"""
from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from src.config import RAW_ROOT, YOLO_HEAD_ROOT


def parse_xml(xml_path: Path) -> tuple[int, int, list[tuple[float, float, float, float]]]:
    """解析单个 VOC 标注，返回 (宽, 高, [(xmin, ymin, xmax, ymax), ...])。"""
    root = ET.parse(xml_path).getroot()
    width = int(root.find("size/width").text)
    height = int(root.find("size/height").text)
    boxes = []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        xmin, ymin = float(b.find("xmin").text), float(b.find("ymin").text)
        xmax, ymax = float(b.find("xmax").text), float(b.find("ymax").text)
        # 裁剪到图像范围内
        xmin, xmax = max(0.0, xmin), min(float(width), xmax)
        ymin, ymax = max(0.0, ymin), min(float(height), ymax)
        if xmax - xmin < 2 or ymax - ymin < 2:      # 退化框直接丢弃
            continue
        boxes.append((xmin, ymin, xmax, ymax))
    return width, height, boxes


def to_yolo_line(box: tuple[float, float, float, float], w: int, h: int, cls: int = 0) -> str:
    """VOC 绝对坐标 → YOLO 归一化中心点格式。"""
    xmin, ymin, xmax, ymax = box
    cx = (xmin + xmax) / 2 / w
    cy = (ymin + ymax) / 2 / h
    bw = (xmax - xmin) / w
    bh = (ymax - ymin) / h
    return f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def convert_split(split: str, out_root: Path, raw_root: Path) -> tuple[int, int]:
    """转换一个划分，返回 (图片数, 框数)。"""
    ids = (raw_root / "ImageSets" / "Main" / f"{split}.txt").read_text().split()
    img_dir = out_root / "images" / split
    lbl_dir = out_root / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    n_img, n_box = 0, 0
    for name in ids:
        xml_path = raw_root / "Annotations" / f"{name}.xml"
        img_path = raw_root / "JPEGImages" / f"{name}.jpg"
        if not xml_path.exists() or not img_path.exists():
            print(f"[WARN] 缺失文件，跳过：{name}")
            continue
        w, h, boxes = parse_xml(xml_path)
        lines = [to_yolo_line(b, w, h, 0) for b in boxes]
        (lbl_dir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        shutil.copy2(img_path, img_dir / img_path.name)
        n_img += 1
        n_box += len(boxes)
    return n_img, n_box


def write_yaml(out_root: Path, names: list[str]) -> Path:
    """写 ultralytics 数据集配置 yaml。"""
    yaml_path = out_root / "dataset.yaml"
    body = (
        f"# 自动生成：{out_root.name}\n"
        f"path: {out_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {len(names)}\n"
        f"names: {names}\n"
    )
    yaml_path.write_text(body, encoding="utf-8")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="SCUT_HEAD VOC → YOLO 转换")
    parser.add_argument("--raw", type=Path, default=RAW_ROOT, help="原始 VOC 根目录")
    parser.add_argument("--out", type=Path, default=YOLO_HEAD_ROOT, help="输出 YOLO 数据集目录")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    total_img = total_box = 0
    for split in ("train", "val", "test"):
        n_img, n_box = convert_split(split, args.out, args.raw)
        print(f"[{split:5s}] 图片 {n_img:5d} 张，标注框 {n_box:6d} 个")
        total_img += n_img
        total_box += n_box
    yaml_path = write_yaml(args.out, ["head"])
    print(f"合计：图片 {total_img} 张，标注框 {total_box} 个")
    print(f"数据集配置：{yaml_path}")


if __name__ == "__main__":
    main()
