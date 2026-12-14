# -*- coding: utf-8 -*-
"""抽样生成「人工复核」拼图与待标注 CSV。

用途：
    6DRepNet 伪标签没有真值，无法判断阈值是否合理。
    这里从指定划分里抽一批头部框，拼成带编号的图，
    人工（或由助手看图）逐个判断 up / no_up / unknown，
    再用 src/tools/eval_human_labels.py 评估伪标签与模型。

    抽样时按头部尺寸分层：大框（>=40px）便于判断，小框（28~40px）用来验证尺寸影响。

输出：
    outputs/review/sheets/sheet_XXX.jpg     拼图（左上角为编号）
    outputs/review/human_labels.csv         待标注清单（label 列留空）

用法：
    python -m src.tools.make_review_sheets --split test --big 160 --small 80
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np

from src.config import REVIEW_DIR, YOLO_HEAD_ROOT
from src.data.pseudo_label import load_yolo_labels, yolo_to_xyxy
from src.utils.cv_io import imread, imwrite

CELL = 128          # 每格边长
COLS = 8
ROWS = 5
CONTEXT = 1.8       # 裁剪外扩系数：多带一点肩颈上下文，便于人工判断


def crop_with_context(img: np.ndarray, box: np.ndarray, expand: float) -> np.ndarray:
    """按框裁剪并外扩，返回正方形区域（不足处补黑边）。"""
    h, w = img.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = max(box[2] - box[0], box[3] - box[1]) * expand
    x1, y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x2, y2 = x1 + int(round(side)), y1 + int(round(side))
    pad_l, pad_t = max(0, -x1), max(0, -y1)
    pad_r, pad_b = max(0, x2 - w), max(0, y2 - h)
    patch = img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if pad_l or pad_t or pad_r or pad_b:
        patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return cv2.resize(patch, (CELL, CELL), interpolation=cv2.INTER_CUBIC)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成人工复核拼图")
    parser.add_argument("--split", default="test")
    parser.add_argument("--big", type=int, default=160, help="尺寸 >=40px 的抽样数量")
    parser.add_argument("--small", type=int, default=80, help="尺寸 28~40px 的抽样数量")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    img_dir = YOLO_HEAD_ROOT / "images" / args.split
    lbl_dir = YOLO_HEAD_ROOT / "labels" / args.split

    # 收集候选框
    big_pool: list[dict] = []
    small_pool: list[dict] = []
    for p in sorted(img_dir.glob("*.jpg")):
        labels = load_yolo_labels(lbl_dir / f"{p.stem}.txt")
        if len(labels) == 0:
            continue
        img = imread(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = yolo_to_xyxy(labels, w, h)
        for i, box in enumerate(boxes):
            size = float(min(box[2] - box[0], box[3] - box[1]))
            item = {"image": p.name, "box_index": i, "x1": box[0], "y1": box[1],
                    "x2": box[2], "y2": box[3], "size": size}
            if size >= 40:
                big_pool.append(item)
            elif size >= 28:
                small_pool.append(item)

    rng.shuffle(big_pool)
    rng.shuffle(small_pool)
    samples = big_pool[: args.big] + small_pool[: args.small]
    print(f"候选：大框 {len(big_pool)}，小框 {len(small_pool)}；抽取 {len(samples)}")

    out_dir = REVIEW_DIR / "sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("sheet_*.jpg"):
        old.unlink()

    per_sheet = COLS * ROWS
    rows: list[dict] = []
    cache: dict[str, np.ndarray] = {}
    for idx, item in enumerate(samples):
        if item["image"] not in cache:
            cache.clear()                       # 只缓存当前图片，控制内存
            cache[item["image"]] = imread(img_dir / item["image"])
        tile = crop_with_context(cache[item["image"]], np.array([item["x1"], item["y1"], item["x2"], item["y2"]]), CONTEXT)
        cv2.putText(tile, str(idx), (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(tile, str(idx), (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(tile, f"{item['size']:.0f}px", (4, CELL - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

        sheet_no = idx // per_sheet
        r, c = divmod(idx % per_sheet, COLS)
        if idx % per_sheet == 0:
            sheet = np.full((ROWS * CELL, COLS * CELL, 3), 30, dtype=np.uint8)
        sheet[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = tile
        if idx % per_sheet == per_sheet - 1 or idx == len(samples) - 1:
            imwrite(out_dir / f"sheet_{sheet_no:03d}.jpg", sheet)

        rows.append({
            "id": idx,
            "sheet": sheet_no,
            "split": args.split,
            "image": item["image"],
            "box_index": item["box_index"],
            "x1": f"{item['x1']:.1f}", "y1": f"{item['y1']:.1f}",
            "x2": f"{item['x2']:.1f}", "y2": f"{item['y2']:.1f}",
            "size": f"{item['size']:.1f}",
            "label": "",            # 人工填写：up / no_up / unknown
        })

    csv_path = REVIEW_DIR / "human_labels.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"拼图目录：{out_dir}（每张 {per_sheet} 个，共 {(len(samples) + per_sheet - 1) // per_sheet} 张）")
    print(f"待标注清单：{csv_path}")


if __name__ == "__main__":
    main()
