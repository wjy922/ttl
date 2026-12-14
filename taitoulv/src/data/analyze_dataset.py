# -*- coding: utf-8 -*-
"""数据可行性分析：统计 SCUT_HEAD 的目标尺度、密度、遮挡与光照分布。

用于回答"这份数据能否支撑抬头率任务"以及"哪些场景是短板"。
输出：
    outputs/analysis/dataset_stats.json    数值统计
    outputs/analysis/dataset_report.png    尺度/密度/亮度分布图

用法：
    python -m src.data.analyze_dataset
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import OUTPUTS_DIR, RAW_ROOT
from src.utils.cv_io import imread


def iou_matrix(boxes: np.ndarray) -> np.ndarray:
    """计算 N×N 的 IoU 矩阵（boxes: N×4，xyxy）。"""
    if len(boxes) == 0:
        return np.zeros((0, 0), dtype=np.float32)
    x1 = np.maximum(boxes[:, None, 0], boxes[None, :, 0])
    y1 = np.maximum(boxes[:, None, 1], boxes[None, :, 1])
    x2 = np.minimum(boxes[:, None, 2], boxes[None, :, 2])
    y2 = np.minimum(boxes[:, None, 3], boxes[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area[:, None] + area[None, :] - inter
    return inter / np.maximum(union, 1e-6)


def analyze(raw_root: Path = RAW_ROOT) -> dict:
    """遍历标注与图片，返回统计字典。"""
    ann_dir = raw_root / "Annotations"
    img_dir = raw_root / "JPEGImages"

    widths, heights, counts = [], [], []
    overlap_ratio = []          # 每张图内最大 IoU（遮挡/重叠代理指标）
    brightness = []             # 每张图平均亮度（光照代理指标）
    small_ratio = []            # 每张图小目标占比（宽<16px）
    cls_counter: Counter = Counter()

    for xml_path in sorted(ann_dir.glob("*.xml")):
        import xml.etree.ElementTree as ET

        root = ET.parse(xml_path).getroot()
        w = int(root.find("size/width").text)
        h = int(root.find("size/height").text)
        boxes = []
        for obj in root.findall("object"):
            cls_counter[obj.find("name").text] += 1
            b = obj.find("bndbox")
            x1, y1 = float(b.find("xmin").text), float(b.find("ymin").text)
            x2, y2 = float(b.find("xmax").text), float(b.find("ymax").text)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            boxes.append([x1, y1, x2, y2])
            widths.append(x2 - x1)
            heights.append(y2 - y1)
        boxes_arr = np.array(boxes, dtype=np.float32).reshape(-1, 4)
        counts.append(len(boxes))

        if len(boxes_arr) > 1:
            m = iou_matrix(boxes_arr)
            np.fill_diagonal(m, 0)
            overlap_ratio.append(float(m.max()))
        else:
            overlap_ratio.append(0.0)
        if len(boxes_arr):
            small_ratio.append(float((boxes_arr[:, 2] - boxes_arr[:, 0] < 16).mean()))
        else:
            small_ratio.append(0.0)

        img_path = img_dir / f"{xml_path.stem}.jpg"
        img = imread(img_path)
        if img is not None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            brightness.append(float(gray.mean()))
        else:
            brightness.append(float("nan"))

    widths_a = np.array(widths)
    heights_a = np.array(heights)
    counts_a = np.array(counts)
    bright_a = np.array(brightness)
    overlap_a = np.array(overlap_ratio)

    def pct(a: np.ndarray, q: float) -> float:
        return float(np.percentile(a, q)) if a.size else 0.0

    stats = {
        "num_images": len(counts),
        "num_boxes": int(len(widths)),
        "classes": dict(cls_counter),
        "box_width": {"median": pct(widths_a, 50), "p10": pct(widths_a, 10), "p90": pct(widths_a, 90)},
        "box_height": {"median": pct(heights_a, 50), "p10": pct(heights_a, 10), "p90": pct(heights_a, 90)},
        "small_box_ratio_w_lt_16": float((widths_a < 16).mean()) if widths_a.size else 0.0,
        "small_box_ratio_w_lt_12": float((widths_a < 12).mean()) if widths_a.size else 0.0,
        "per_image_count": {"mean": float(counts_a.mean()), "min": int(counts_a.min()), "max": int(counts_a.max())},
        "overlap": {"mean_max_iou": float(overlap_a.mean()), "ratio_iou_gt_0.3": float((overlap_a > 0.3).mean())},
        "brightness": {"mean": float(np.nanmean(bright_a)), "p10": pct(bright_a, 10), "p90": pct(bright_a, 90)},
    }
    return {
        "stats": stats,
        "raw": {
            "widths": widths_a, "heights": heights_a, "counts": counts_a,
            "brightness": bright_a, "overlap": overlap_a, "small_ratio": np.array(small_ratio),
        },
    }


def plot(result: dict, out_png: Path) -> None:
    """画四联图：框宽分布、每图人数、亮度分布、框宽 vs 亮度散点。"""
    raw, stats = result["raw"], result["stats"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].hist(raw["widths"], bins=60, color="#4C78A8")
    axes[0, 0].axvline(stats["box_width"]["median"], color="red", ls="--",
                       label=f"median={stats['box_width']['median']:.0f}px")
    axes[0, 0].set_title("Head box width (px)")
    axes[0, 0].legend()

    axes[0, 1].hist(raw["counts"], bins=40, color="#72B7B2")
    axes[0, 1].set_title("Heads per image")

    axes[1, 0].hist(raw["brightness"], bins=40, color="#F58518")
    axes[1, 0].set_title("Mean brightness (0-255)")

    axes[1, 1].scatter(raw["brightness"], raw["counts"], s=6, alpha=0.4, color="#54A24B")
    axes[1, 1].set_xlabel("brightness")
    axes[1, 1].set_ylabel("heads")
    axes[1, 1].set_title("Brightness vs head count")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    result = analyze()
    out_dir = OUTPUTS_DIR / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dataset_stats.json").write_text(
        json.dumps(result["stats"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot(result, out_dir / "dataset_report.png")
    print(json.dumps(result["stats"], ensure_ascii=False, indent=2))
    print(f"统计与图表已输出到：{out_dir}")


if __name__ == "__main__":
    main()
