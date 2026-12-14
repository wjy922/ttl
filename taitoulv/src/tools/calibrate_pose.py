# -*- coding: utf-8 -*-
"""标定 6DRepNet 的 pitch 符号与阈值是否合理。

做法：抽样若干张图，对所有头部框预测欧拉角，
      打印角度分布，并把 pitch 最高/最低的若干头部小图拼成对照图，
      人工看图确认"pitch 大的一侧是低头还是抬头"，
      然后把结论写进 src/config.py 的 PITCH_DOWN_SIGN。

用法：
    python -m src.tools.calibrate_pose --num-images 30 --topk 40
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.config import OUTPUTS_DIR, YOLO_HEAD_ROOT
from src.data.pseudo_label import load_yolo_labels, yolo_to_xyxy
from src.models.head_pose import HeadPoseEstimator
from src.utils.cv_io import imread, imwrite


def montage_with_values(crops: list[np.ndarray], values: list[float], cols: int = 10, cell: int = 72) -> np.ndarray:
    """拼图并在小图左上角标注 pitch 数值（ASCII，cv2.putText 即可）。"""
    rows = (len(crops) + cols - 1) // cols
    canvas = np.full((rows * cell, cols * cell, 3), 255, dtype=np.uint8)
    for i, (crop, val) in enumerate(zip(crops, values)):
        r, c = divmod(i, cols)
        tile = cv2.resize(crop, (cell, cell), interpolation=cv2.INTER_CUBIC)
        cv2.putText(tile, f"{val:+.0f}", (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
        canvas[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = tile
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="6DRepNet pitch 符号标定")
    parser.add_argument("--num-images", type=int, default=30)
    parser.add_argument("--topk", type=int, default=40)
    parser.add_argument("--split", default="train")
    parser.add_argument("--min-size", type=float, default=0.0,
                        help="只用宽高都大于该像素值的头部框（远距离小框姿态噪声大，标定时建议 28 以上）")
    args = parser.parse_args()

    estimator = HeadPoseEstimator()
    img_paths = sorted((YOLO_HEAD_ROOT / "images" / args.split).glob("*.jpg"))[: args.num_images]

    all_crops: list[np.ndarray] = []
    all_angles: list[np.ndarray] = []
    for p in img_paths:
        img = imread(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = yolo_to_xyxy(load_yolo_labels(YOLO_HEAD_ROOT / "labels" / args.split / f"{p.stem}.txt"), w, h)
        if len(boxes) == 0:
            continue
        if args.min_size > 0:
            keep = (boxes[:, 2] - boxes[:, 0] >= args.min_size) & (boxes[:, 3] - boxes[:, 1] >= args.min_size)
            boxes = boxes[keep]
            if len(boxes) == 0:
                continue
        crops = estimator.crop_heads(img, boxes)
        angles = estimator.predict(crops)
        all_crops.extend(crops)
        all_angles.append(angles)

    if not all_angles:
        print("没有可用的头部框")
        return
    angles = np.concatenate(all_angles, axis=0)
    print(f"样本数：{len(angles)}")
    for i, name in enumerate(["pitch", "yaw", "roll"]):
        a = angles[:, i]
        print(f"{name:5s} mean={a.mean():+7.2f}  p5={np.percentile(a, 5):+7.2f}  "
              f"p50={np.percentile(a, 50):+7.2f}  p95={np.percentile(a, 95):+7.2f}")

    order = np.argsort(angles[:, 0])
    low_idx, high_idx = order[: args.topk], order[-args.topk :]
    out_dir = OUTPUTS_DIR / "analysis"
    imwrite(out_dir / "calib_pitch_low.jpg",
            montage_with_values([all_crops[i] for i in low_idx], [angles[i, 0] for i in low_idx]))
    imwrite(out_dir / "calib_pitch_high.jpg",
            montage_with_values([all_crops[i] for i in high_idx], [angles[i, 0] for i in high_idx]))
    print(f"对照图已输出：{out_dir / 'calib_pitch_low.jpg'}（pitch 最小）")
    print(f"对照图已输出：{out_dir / 'calib_pitch_high.jpg'}（pitch 最大）")
    print("请人工确认：pitch 数值大的一侧是低头还是抬头，"
          "若 pitch 大 = 低头，则 PITCH_DOWN_SIGN = +1；反之为 -1。")


if __name__ == "__main__":
    main()
