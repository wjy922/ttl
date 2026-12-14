# -*- coding: utf-8 -*-
"""训练脚本：单类头部检测（到课人数）与两类抬头检测（抬头率）。

用法：
    python -m src.train --task head                  # 单类头部检测
    python -m src.train --task updown                # 两类 up/no_up
    python -m src.train --task updown --epochs 50 --batch 8 --imgsz 1280 --lr0 0.01
    python -m src.train --task head --model weights/yolo11s.pt --out weights/head_yolo11s.pt --name head_yolo11s

调参入口（模型效果不好时）：
    --imgsz     输入尺寸（远距离小目标建议 1280~1536）
    --batch     批大小（8GB 显存 1280 尺寸建议 8）
    --lr0/--lrf 学习率初值/终值
    --dropout   分类头 dropout（过拟合时加大）
    --weight-decay 正则强度
    --optimizer SGD/AdamW/auto
    --close-mosaic 最后多少个 epoch 关闭 mosaic 增强
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.config import HEAD_WEIGHT, PRETRAINED, RUNS_DIR, TRAIN, UPDOWN_WEIGHT, YOLO_HEAD_ROOT, YOLO_UPDOWN_ROOT
from src.utils.cv_io import patch_cv2

TASKS = {
    "head": (YOLO_HEAD_ROOT, HEAD_WEIGHT, "head_yolo11n"),
    "updown": (YOLO_UPDOWN_ROOT, UPDOWN_WEIGHT, "updown_yolo11n"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO11n 训练")
    parser.add_argument("--task", default="head", choices=list(TASKS))
    parser.add_argument("--epochs", type=int, default=TRAIN["epochs"])
    parser.add_argument("--batch", type=int, default=TRAIN["batch"])
    parser.add_argument("--imgsz", type=int, default=TRAIN["imgsz"])
    parser.add_argument("--lr0", type=float, default=TRAIN["lr0"])
    parser.add_argument("--lrf", type=float, default=TRAIN["lrf"])
    parser.add_argument("--optimizer", default=TRAIN["optimizer"])
    parser.add_argument("--weight-decay", type=float, default=TRAIN["weight_decay"])
    parser.add_argument("--dropout", type=float, default=TRAIN["dropout"])
    parser.add_argument("--close-mosaic", type=int, default=TRAIN["close_mosaic"])
    parser.add_argument("--patience", type=int, default=TRAIN["patience"])
    parser.add_argument("--device", default=None, help="如 0 或 cpu，默认自动")
    parser.add_argument("--model", default=None,
                        help="预训练权重路径，默认 weights/yolo11n.pt；换更大的模型用 weights/yolo11s.pt")
    parser.add_argument("--out", default=None, help="训练完成后 best.pt 的输出路径，默认按任务固定")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default=None, help="本次训练输出目录名")
    parser.add_argument("--resume", action="store_true", help="从上次 last.pt 继续训练")
    args = parser.parse_args()

    patch_cv2()                     # 关键：工程路径含中文，cv2.imread 需要兼容封装
    from ultralytics import YOLO

    dataset_root, out_weight, default_name = TASKS[args.task]
    yaml_path = dataset_root / "dataset.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"缺少数据集配置 {yaml_path}，请先运行数据转换/伪标签脚本")

    name = args.name or default_name
    out_weight = Path(args.out) if args.out else out_weight
    last_pt = RUNS_DIR / name / "weights" / "last.pt"
    if args.resume and last_pt.exists():
        model = YOLO(str(last_pt))
    elif args.model:
        model = YOLO(args.model)
    else:
        model = YOLO(str(PRETRAINED) if PRETRAINED.exists() else "yolo11n.pt")

    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr0,
        lrf=args.lrf,
        optimizer=args.optimizer,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        close_mosaic=args.close_mosaic,
        patience=args.patience,
        device=args.device,
        workers=args.workers,
        project=str(RUNS_DIR),
        name=name,
        exist_ok=True,
        # 数据增强
        hsv_h=TRAIN["hsv_h"], hsv_s=TRAIN["hsv_s"], hsv_v=TRAIN["hsv_v"],
        degrees=TRAIN["degrees"], translate=TRAIN["translate"],
        scale=TRAIN["scale"], shear=TRAIN["shear"],
        fliplr=TRAIN["fliplr"], mosaic=TRAIN["mosaic"],
        erasing=TRAIN["erasing"],
        plots=True,
        verbose=True,
    )

    best = RUNS_DIR / name / "weights" / "best.pt"
    if best.exists():
        out_weight.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, out_weight)
        print(f"最佳权重已复制到：{out_weight}")
    else:
        print("[WARN] 未找到 best.pt，请检查训练日志")


if __name__ == "__main__":
    main()
