# -*- coding: utf-8 -*-
"""用 6DRepNet 给 SCUT_HEAD 的头部框自动打 up / no_up 伪标签。

流程：
    读取 datasets/yolo_head 的图片与头部框
      → 裁头 → 6DRepNet 预测欧拉角（已按头部尺寸去偏）
      → 按 config 阈值判定 up / no_up
      → 写出 datasets/yolo_updown（两类 YOLO 标签）
      → 写出 outputs/review/pseudo_labels.csv 与不确定样本拼图，供人工复核

关于小头部框：
    实测（src/tools/measure_pose_size_bias.py）表明头部小于 28px 时姿态角度
    有 10° 以上的系统偏差、MAE 约 30°，属于"低可信"标签。
    默认仍然给它们打标签（保证两类模型对远距离头部也有覆盖），
    并在复核清单里用 reliable=0 标出；若想让训练集只保留可信标签，
    用 --min-size 28 把小框从标签里剔除（它们会变成背景）。

用法：
    python -m src.data.pseudo_label --split train
    python -m src.data.pseudo_label --split all
    python -m src.data.pseudo_label --split all --min-size 28
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

from src.config import (
    MIN_HEAD_SIZE_FOR_POSE,
    REVIEW_DIR,
    UPDOWN_CLASSES,
    YOLO_HEAD_ROOT,
    YOLO_UPDOWN_ROOT,
)
from src.models.head_pose import HeadPoseEstimator, judge_pose
from src.utils.cv_io import imread, imwrite


def load_yolo_labels(path: Path) -> np.ndarray:
    """读取 YOLO 标签，返回 (N,5) 的 [cls, cx, cy, w, h]（归一化）。"""
    if not path.exists():
        return np.zeros((0, 5), dtype=np.float32)
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 5:
            rows.append([float(x) for x in parts])
    return np.array(rows, dtype=np.float32).reshape(-1, 5)


def yolo_to_xyxy(labels: np.ndarray, w: int, h: int) -> np.ndarray:
    """归一化 YOLO 框 → 像素 xyxy。"""
    if len(labels) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    cx, cy, bw, bh = labels[:, 1] * w, labels[:, 2] * h, labels[:, 3] * w, labels[:, 4] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1).astype(np.float32)


def make_montage(crops: list[np.ndarray], cols: int = 10, cell: int = 64) -> np.ndarray:
    """把若干小图拼成一张复核拼图。"""
    if not crops:
        return np.zeros((cell, cell, 3), dtype=np.uint8)
    rows = (len(crops) + cols - 1) // cols
    canvas = np.full((rows * cell, cols * cell, 3), 255, dtype=np.uint8)
    import cv2

    for i, crop in enumerate(crops):
        r, c = divmod(i, cols)
        resized = cv2.resize(crop, (cell, cell), interpolation=cv2.INTER_CUBIC)
        canvas[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = resized
    return canvas


def process_split(
    split: str,
    estimator: HeadPoseEstimator,
    min_size: float,
    review_rows: list[dict],
    uncertain_crops: list[np.ndarray],
    limit: int | None = None,
) -> dict:
    """处理一个划分，返回统计。"""
    img_dir = YOLO_HEAD_ROOT / "images" / split
    lbl_dir = YOLO_HEAD_ROOT / "labels" / split
    out_img = YOLO_UPDOWN_ROOT / "images" / split
    out_lbl = YOLO_UPDOWN_ROOT / "labels" / split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    img_paths = sorted(img_dir.glob("*.jpg"))
    if limit:
        img_paths = img_paths[:limit]

    counter = {"up": 0, "no_up": 0, "dropped": 0, "uncertain": 0, "low_reliable": 0,
               "images": 0, "boxes": 0}
    for img_path in img_paths:
        img = imread(img_path)
        if img is None:
            print(f"[WARN] 读图失败，跳过：{img_path.name}")
            continue
        h, w = img.shape[:2]
        labels = load_yolo_labels(lbl_dir / f"{img_path.stem}.txt")
        boxes = yolo_to_xyxy(labels, w, h)
        counter["images"] += 1
        counter["boxes"] += len(boxes)
        if len(boxes) == 0:
            (out_lbl / f"{img_path.stem}.txt").write_text("", encoding="utf-8")
            shutil.copy2(img_path, out_img / img_path.name)
            continue

        sizes = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
        crops = estimator.crop_heads(img, boxes)
        angles = estimator.predict(crops)          # 已按尺寸去偏

        new_lines = []
        for i, box in enumerate(boxes):
            p, y, r = [float(v) for v in angles[i]]
            label, uncertain = judge_pose(p, y, r)
            reliable = int(sizes[i] >= MIN_HEAD_SIZE_FOR_POSE)
            counter[label] += 1
            if not reliable:
                counter["low_reliable"] += 1
            if uncertain:
                counter["uncertain"] += 1
                uncertain_crops.append(crops[i])

            review_rows.append({
                "split": split,
                "image": img_path.name,
                "box_index": i,
                "x1": f"{box[0]:.1f}", "y1": f"{box[1]:.1f}",
                "x2": f"{box[2]:.1f}", "y2": f"{box[3]:.1f}",
                "size": f"{sizes[i]:.1f}",
                "pitch": f"{p:.2f}", "yaw": f"{y:.2f}", "roll": f"{r:.2f}",
                "label": label,
                "uncertain": int(uncertain),
                "reliable": reliable,
            })

            if sizes[i] < min_size:              # 小于 --min-size 的框不写入标签（视为背景）
                counter["dropped"] += 1
                continue
            cls = UPDOWN_CLASSES.index(label)
            cx = (box[0] + box[2]) / 2 / w
            cy = (box[1] + box[3]) / 2 / h
            bw = (box[2] - box[0]) / w
            bh = (box[3] - box[1]) / h
            new_lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        (out_lbl / f"{img_path.stem}.txt").write_text(
            "\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8"
        )
        shutil.copy2(img_path, out_img / img_path.name)

    return counter


def write_yaml() -> Path:
    """写两类数据集配置。"""
    yaml_path = YOLO_UPDOWN_ROOT / "dataset.yaml"
    yaml_path.write_text(
        f"# 自动生成：两类抬头/未抬头伪标签数据集\n"
        f"path: {YOLO_UPDOWN_ROOT.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {len(UPDOWN_CLASSES)}\n"
        f"names: {UPDOWN_CLASSES}\n",
        encoding="utf-8",
    )
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="6DRepNet 伪标签生成")
    parser.add_argument("--split", default="all", choices=["train", "val", "test", "all"])
    parser.add_argument("--min-size", type=float, default=0.0,
                        help="小于该边长(px)的头部框不写入标签；0 表示全部保留（默认）")
    parser.add_argument("--limit", type=int, default=None, help="每个划分只处理前 N 张（调试用）")
    parser.add_argument("--batch", type=int, default=64, help="6DRepNet 批大小")
    args = parser.parse_args()

    estimator = HeadPoseEstimator(batch_size=args.batch)
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]

    review_rows: list[dict] = []
    uncertain_crops: list[np.ndarray] = []
    total = {"up": 0, "no_up": 0, "dropped": 0, "uncertain": 0, "low_reliable": 0,
             "images": 0, "boxes": 0}
    for split in splits:
        stat = process_split(split, estimator, args.min_size, review_rows, uncertain_crops, args.limit)
        print(f"[{split}] {stat}")
        for k in total:
            total[k] += stat[k]

    yaml_path = write_yaml()

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REVIEW_DIR / "pseudo_labels.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(review_rows[0].keys()) if review_rows else [])
        writer.writeheader()
        writer.writerows(review_rows)

    # 不确定样本拼图（每张 100 个，便于人工快速过一遍）
    per_sheet = 100
    for i in range(0, len(uncertain_crops), per_sheet):
        sheet = make_montage(uncertain_crops[i : i + per_sheet])
        imwrite(REVIEW_DIR / f"uncertain_{i // per_sheet:03d}.jpg", sheet)

    print(f"合计：{total}")
    print(f"伪标签数据集：{YOLO_UPDOWN_ROOT}")
    print(f"数据集配置：{yaml_path}")
    print(f"复核清单：{csv_path}（共 {len(review_rows)} 条，其中不确定 {total['uncertain']} 条）")


if __name__ == "__main__":
    main()
