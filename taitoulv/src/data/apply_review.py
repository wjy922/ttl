# -*- coding: utf-8 -*-
"""把人工复核后的 CSV 回写为两类 YOLO 标签。

用法：
    1) 打开 outputs/review/pseudo_labels.csv，只改 label 列（up / no_up / unknown）；
    2) python -m src.data.apply_review --csv outputs/review/pseudo_labels.csv

说明：
    * CSV 是伪标签的唯一数据源，回写时按 CSV 重新生成整份标签，
      因此只要 label 列改对，标签文件就同步更新。
    * unknown 的处理方式与 pseudo_label.py 一致（--unknown-as）。
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from src.config import UPDOWN_CLASSES, YOLO_HEAD_ROOT, YOLO_UPDOWN_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="人工复核结果回写")
    parser.add_argument("--csv", type=Path, default=None, help="复核后的 CSV 路径")
    parser.add_argument("--unknown-as", default="drop", choices=["drop", "no_up", "up"])
    args = parser.parse_args()

    csv_path = args.csv or (YOLO_UPDOWN_ROOT.parent.parent / "outputs" / "review" / "pseudo_labels.csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"找不到复核文件：{csv_path}")

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            groups[(row["split"], row["image"])].append(row)

    written, n_box = 0, 0
    for (split, image), rows in groups.items():
        img_path = YOLO_HEAD_ROOT / "images" / split / image
        lbl_path = YOLO_UPDOWN_ROOT / "labels" / split / f"{Path(image).stem}.txt"
        lbl_path.parent.mkdir(parents=True, exist_ok=True)

        # 用图片真实尺寸做归一化（不依赖 CSV 里的像素坐标精度）
        from PIL import Image

        with Image.open(img_path) as im:
            w, h = im.size

        lines = []
        for row in rows:
            label = row["label"].strip()
            if label == "unknown":
                if args.unknown_as == "drop":
                    continue
                label = args.unknown_as
            if label not in UPDOWN_CLASSES:
                raise ValueError(f"非法标签 {label}（{image} 第 {row['box_index']} 框）")
            x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            lines.append(f"{UPDOWN_CLASSES.index(label)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written += 1
        n_box += len(lines)

    print(f"已回写 {written} 个标签文件，共 {n_box} 个框 → {YOLO_UPDOWN_ROOT / 'labels'}")


if __name__ == "__main__":
    main()
