# -*- coding: utf-8 -*-
"""图片检测：支持单张图片或整个目录。

用法：
    python -m src.infer_image --source test.jpg --mode yolo2
    python -m src.infer_image --source datasets/yolo_head/images/test --mode pose --limit 20
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import CONF_THR, EXPECTED_STUDENTS, IMGSZ, OUTPUTS_DIR
from src.core.pipeline import HeadUpPipeline
from src.core.runner import process_image
from src.utils.cv_io import imread, imwrite, patch_cv2

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="图片检测")
    parser.add_argument("--source", required=True, help="图片路径或目录")
    parser.add_argument("--mode", default="yolo2", choices=["yolo2", "pose"])
    parser.add_argument("--conf", type=float, default=CONF_THR)
    parser.add_argument("--imgsz", type=int, default=IMGSZ)
    parser.add_argument("--expected", type=int, default=EXPECTED_STUDENTS, help="应到人数")
    parser.add_argument("--limit", type=int, default=None, help="目录模式下最多处理多少张")
    parser.add_argument("--tile", type=int, default=1,
                        help="切片推理：把图片切成 N×N 个重叠块分别检测（高密度场景用，1 表示不切片）")
    parser.add_argument("--out", type=Path, default=OUTPUTS_DIR / "infer_image")
    args = parser.parse_args()

    patch_cv2()
    source = Path(args.source)
    paths = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.suffix.lower() in IMG_EXT)
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        raise SystemExit(f"没有找到图片：{source}")

    pipeline = HeadUpPipeline(mode=args.mode, conf=args.conf, imgsz=args.imgsz, tile=args.tile)
    args.out.mkdir(parents=True, exist_ok=True)

    all_summary = []
    for p in paths:
        img = imread(p)
        if img is None:
            print(f"[WARN] 读图失败，跳过：{p}")
            continue
        annotated, summary = process_image(img, pipeline, expected=args.expected)
        imwrite(args.out / p.name, annotated)
        summary["image"] = p.name
        all_summary.append(summary)
        print(f"{p.name}: 到课 {summary['attend']} 人，抬头 {summary['up']} 人，"
              f"未抬头 {summary['no_up']} 人，未知 {summary['unknown']} 人，"
              f"抬头率区间 {summary['head_up_rate'] * 100:.1f}% ~ {summary['head_up_rate_upper'] * 100:.1f}%"
              f"（覆盖率 {summary['coverage'] * 100:.1f}%）")

    (args.out / "summary.json").write_text(json.dumps(all_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已输出到：{args.out}")


if __name__ == "__main__":
    main()
