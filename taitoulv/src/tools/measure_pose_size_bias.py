# -*- coding: utf-8 -*-
"""测量「头部框尺寸」对 6DRepNet 姿态估计的影响（受控实验）。

做法：
    1. 从训练集里挑出尺寸足够大（默认 >= 56px）的头部框，作为"高分辨率参考"；
    2. 把这些头部小图用 INTER_AREA 缩小到 8/12/16/20/24/28/32/40/48 px；
    3. 再送进 6DRepNet，与原始高分辨率结果相减，得到各尺寸下的偏差与误差。

用途：
    * 决定 src/config.py 里 MIN_HEAD_SIZE_FOR_POSE（小于该尺寸的姿态不可信）；
    * 生成 src/config.py 里 POSE_SIZE_BIAS 去偏表；
    * 为报告提供"远距离小目标导致姿态噪声"的量化证据。

输出：
    outputs/analysis/pose_size_bias.json
    outputs/analysis/pose_size_bias.png

用法：
    python -m src.tools.measure_pose_size_bias --num-heads 300
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from src.config import OUTPUTS_DIR, YOLO_HEAD_ROOT
from src.data.pseudo_label import load_yolo_labels, yolo_to_xyxy
from src.models.head_pose import HeadPoseEstimator
from src.utils.cv_io import imread

SIZES = [8, 12, 16, 20, 24, 28, 32, 40, 48]


def collect_big_heads(split: str, min_size: float, num_heads: int) -> list[np.ndarray]:
    """收集若干个高分辨率头部小图。"""
    crops: list[np.ndarray] = []
    for p in sorted((YOLO_HEAD_ROOT / "images" / split).glob("*.jpg")):
        img = imread(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = yolo_to_xyxy(load_yolo_labels(YOLO_HEAD_ROOT / "labels" / split / f"{p.stem}.txt"), w, h)
        for box in boxes:
            if min(box[2] - box[0], box[3] - box[1]) >= min_size:
                crops.append(HeadPoseEstimator.crop_heads(img, box[None])[0])
                if len(crops) >= num_heads:
                    return crops
    return crops


def main() -> None:
    parser = argparse.ArgumentParser(description="头部尺寸对姿态估计的影响")
    parser.add_argument("--split", default="train")
    parser.add_argument("--min-size", type=float, default=56.0, help="参考头部的最小边长")
    parser.add_argument("--num-heads", type=int, default=300)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    est = HeadPoseEstimator(batch_size=args.batch)
    crops = collect_big_heads(args.split, args.min_size, args.num_heads)
    if len(crops) < 10:
        raise SystemExit(f"高分辨率头部太少（{len(crops)}），请调小 --min-size")
    print(f"参考头部数：{len(crops)}（最小边长 >= {args.min_size}px）")

    ref = est.predict(crops)
    print(f"参考角度中位数：pitch={np.median(ref[:, 0]):+.1f}  "
          f"yaw={np.median(ref[:, 1]):+.1f}  roll={np.median(ref[:, 2]):+.1f}")

    rows = []
    for size in SIZES:
        small = [cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA) for c in crops]
        ang = est.predict(small)
        diff = ang - ref
        row = {"size": size}
        for i, name in enumerate(["pitch", "yaw", "roll"]):
            row[f"{name}_bias"] = round(float(np.median(diff[:, i])), 2)       # 系统偏差
            row[f"{name}_mae"] = round(float(np.abs(diff[:, i]).mean()), 2)    # 平均绝对误差
        rows.append(row)
        print(f"size={size:>3}px  " + "  ".join(
            f"{n}: bias={row[f'{n}_bias']:+6.1f} MAE={row[f'{n}_mae']:5.1f}"
            for n in ["pitch", "yaw", "roll"]
        ))

    out_dir = OUTPUTS_DIR / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pose_size_bias.json").write_text(
        json.dumps({"min_size": args.min_size, "num_heads": len(crops), "rows": rows},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 画图：偏差与 MAE 随尺寸变化
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = [r["size"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in ["pitch", "yaw", "roll"]:
        axes[0].plot(sizes, [r[f"{name}_bias"] for r in rows], marker="o", label=name)
        axes[1].plot(sizes, [r[f"{name}_mae"] for r in rows], marker="s", label=name)
    axes[0].axhline(0, color="gray", lw=0.8)
    axes[0].set_title("Systematic bias vs head size")
    axes[1].set_title("Mean absolute error vs head size")
    for ax in axes:
        ax.set_xlabel("head size (px)")
        ax.set_ylabel("degree")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "pose_size_bias.png", dpi=120)
    print(f"结果已写入：{out_dir / 'pose_size_bias.json'}")


if __name__ == "__main__":
    main()
