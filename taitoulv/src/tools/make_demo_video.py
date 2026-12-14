# -*- coding: utf-8 -*-
"""把若干张图片合成为伪视频，用于在没有真实课堂视频时做冒烟测试。

SCUT_HEAD Part A 是不同场景的静态图（不是视频抽帧），
所以这里合成的视频只能验证"检测 + 跟踪 + 统计 + 写视频"链路是否跑通，
不能用来评估跟踪去重效果（每帧场景变化，轨迹会不断新建）。

用法：
    python -m src.tools.make_demo_video --start 0 --num 60 --fps 5
    python -m src.tools.make_demo_video --images a.jpg b.jpg --out outputs/demo.mp4
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
import time
from pathlib import Path

import cv2

from src.config import OUTPUTS_DIR, RAW_ROOT
from src.utils.cv_io import imread


def main() -> None:
    parser = argparse.ArgumentParser(description="图片合成伪视频")
    parser.add_argument("--start", type=int, default=0, help="起始图片序号（按文件名排序）")
    parser.add_argument("--num", type=int, default=60, help="图片数量")
    parser.add_argument("--images", nargs="*", default=None, help="直接指定图片路径，优先于 --start/--num")
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--out", default=str(OUTPUTS_DIR / "demo" / "demo.mp4"))
    args = parser.parse_args()

    if args.images:
        paths = [Path(p) for p in args.images]
    else:
        all_imgs = sorted((RAW_ROOT / "JPEGImages").glob("*.jpg"))
        paths = all_imgs[args.start : args.start + args.num]
    if not paths:
        raise SystemExit("没有可用图片")

    first = imread(paths[0])
    if first is None:
        raise SystemExit(f"读图失败：{paths[0]}")
    h, w = first.shape[:2]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 中文路径下 VideoWriter 不稳定，先写临时 ASCII 路径再移动
    tmp = Path(tempfile.gettempdir()) / f"demo_{int(time.time())}.mp4"
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    if not writer.isOpened():
        raise SystemExit("无法创建视频写入器")

    n = 0
    for p in paths:
        img = imread(p)
        if img is None:
            print(f"[WARN] 跳过：{p}")
            continue
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        writer.write(img)
        n += 1
    writer.release()
    shutil.move(str(tmp), str(out_path))
    print(f"已生成 {out_path}（{n} 帧，{w}x{h}，{args.fps} fps）")


if __name__ == "__main__":
    main()
