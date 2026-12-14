# -*- coding: utf-8 -*-
"""测试集评估：标准指标 + 分场景短板定位 + 人数/抬头率误差。

两部分：
    1) 调用 ultralytics 的 val：得到 P / R / mAP50 / mAP50-95，
       并自动输出 PR 曲线、F1 曲线、混淆矩阵等图。
    2) 逐图推理并与真值做 IoU 匹配（自己实现），
       按「亮度 / 目标尺度 / 人数密度」分桶统计精确率、召回率、
       人数计数误差与抬头率误差，用于定位短板场景；
       误差指标同时给出按图 bootstrap 的 95% 置信区间。

用法：
    python -m src.evaluate --task head
    python -m src.evaluate --task updown
    python -m src.evaluate --task head --weight weights/head_yolo11s.pt --skip-val --tile 2 \
        --dump-per-image --name eval_head_s_tile2
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.config import (
    CONF_THR,
    EVAL_BOOTSTRAP,
    EVAL_SEED,
    HEAD_WEIGHT,
    IMGSZ,
    IOU_THR,
    MAX_DET,
    OUTPUTS_DIR,
    RUNS_DIR,
    UPDOWN_WEIGHT,
    YOLO_HEAD_ROOT,
    YOLO_UPDOWN_ROOT,
)
from src.core.detect import detect_heads, iou_matrix
from src.utils.cv_io import imread, patch_cv2

TASKS = {
    "head": (YOLO_HEAD_ROOT, HEAD_WEIGHT, ["head"]),
    "updown": (YOLO_UPDOWN_ROOT, UPDOWN_WEIGHT, ["up", "no_up"]),
}


# ----------------------------------------------------------------------
# 真值与匹配
# ----------------------------------------------------------------------
def load_gt(label_path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """读 YOLO 标签 → (boxes xyxy, classes)。"""
    boxes, classes = [], []
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            c, cx, cy, bw, bh = int(parts[0]), *[float(x) for x in parts[1:]]
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
            classes.append(c)
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=int)
    return np.array(boxes, dtype=np.float32), np.array(classes, dtype=int)


def match_frame(gt_boxes, gt_cls, pr_boxes, pr_cls, iou_thr: float = 0.5) -> dict:
    """贪心匹配，返回每个类别的 tp/fp/fn。"""
    stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    if len(gt_boxes) == 0 and len(pr_boxes) == 0:
        return stats
    ious = iou_matrix(pr_boxes, gt_boxes)
    used_gt = set()
    # 按置信度从高到低匹配（预测顺序已按置信度排序）
    for pi in range(len(pr_boxes)):
        best, best_iou = -1, 0.0
        for gi in range(len(gt_boxes)):
            if gi in used_gt:
                continue
            if ious[pi, gi] > best_iou:
                best, best_iou = gi, ious[pi, gi]
        c = int(pr_cls[pi])
        if best >= 0 and best_iou >= iou_thr:
            used_gt.add(best)
            if int(gt_cls[best]) == c:
                stats[c]["tp"] += 1
            else:                       # 类别错：既算该类 FP，也算真值类 FN
                stats[c]["fp"] += 1
                stats[int(gt_cls[best])]["fn"] += 1
        else:
            stats[c]["fp"] += 1
    for gi in range(len(gt_boxes)):
        if gi not in used_gt:
            stats[int(gt_cls[gi])]["fn"] += 1
    return stats


def prf(tp: int, fp: int, fn: int) -> dict:
    """精确率 / 召回率 / F1。"""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


# ----------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="测试集评估")
    parser.add_argument("--task", default="head", choices=list(TASKS))
    parser.add_argument("--split", default="test")
    parser.add_argument("--imgsz", type=int, default=IMGSZ)
    parser.add_argument("--conf", type=float, default=CONF_THR)
    parser.add_argument("--iou", type=float, default=IOU_THR)
    parser.add_argument("--device", default=None)
    parser.add_argument("--weight", default=None, help="覆盖默认权重，如 weights/head_yolo11s.pt")
    parser.add_argument("--name", default=None, help="评估结果子目录名，默认 eval_<任务>")
    parser.add_argument("--skip-val", action="store_true", help="跳过 ultralytics val，只做分场景分析")
    parser.add_argument("--tile", type=int, default=1,
                        help="切片推理：把图片切成 N×N 个重叠块分别检测（高密度场景用，1 表示不切片）")
    parser.add_argument("--dump-per-image", action="store_true",
                        help="把逐图明细落盘为 CSV，供 src.tools.compare_runs 做配对检验")
    args = parser.parse_args()

    patch_cv2()
    from ultralytics import YOLO

    dataset_root, weight, class_names = TASKS[args.task]
    if args.weight:
        weight = Path(args.weight)
    yaml_path = dataset_root / "dataset.yaml"
    if not weight.exists():
        raise FileNotFoundError(f"缺少权重：{weight}")
    model = YOLO(str(weight))

    eval_name = args.name or f"eval_{args.task}"
    out_dir = OUTPUTS_DIR / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"task": args.task, "split": args.split, "weight": str(weight),
                    "imgsz": args.imgsz, "conf": args.conf, "iou": args.iou}

    # ---------- 1) 标准指标 ----------
    if not args.skip_val:
        metrics = model.val(
            data=str(yaml_path), split=args.split, imgsz=args.imgsz,
            conf=args.conf, iou=args.iou, device=args.device,
            project=str(RUNS_DIR), name=eval_name, exist_ok=True, plots=True, verbose=True,
        )
        box = metrics.box
        per_class = {}
        for i, name in enumerate(class_names):
            per_class[name] = {
                "precision": float(box.p[i]) if i < len(box.p) else 0.0,
                "recall": float(box.r[i]) if i < len(box.r) else 0.0,
                "ap50": float(box.ap50[i]) if i < len(box.ap50) else 0.0,
                "ap50_95": float(box.ap[i]) if i < len(box.ap) else 0.0,
            }
        report["val"] = {
            "mp": float(box.mp), "mr": float(box.mr),
            "map50": float(box.map50), "map50_95": float(box.map),
            "per_class": per_class,
            "plots_dir": str(RUNS_DIR / eval_name),
        }
        print(f"[val] P={box.mp:.4f} R={box.mr:.4f} mAP50={box.map50:.4f} mAP50-95={box.map:.4f}")

    # ---------- 2) 逐图分场景分析 ----------
    img_dir = dataset_root / "images" / args.split
    lbl_dir = dataset_root / "labels" / args.split
    img_paths = sorted(img_dir.glob("*.jpg"))

    records = []
    for p in img_paths:
        img = imread(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_boxes, gt_cls = load_gt(lbl_dir / f"{p.stem}.txt", w, h)
        pr_boxes, _, pr_cls = detect_heads(model, img, conf=args.conf, iou=args.iou, imgsz=args.imgsz,
                                           tile=args.tile, max_det=MAX_DET, device=args.device)

        stat = match_frame(gt_boxes, gt_cls, pr_boxes, pr_cls)
        gray_mean = float(img.mean())
        median_w = float(np.median(gt_boxes[:, 2] - gt_boxes[:, 0])) if len(gt_boxes) else 0.0
        gt_count, pred_count = len(gt_boxes), len(pr_boxes)
        rec = {
            "image": p.name,
            "brightness": gray_mean,
            "gt_count": gt_count,
            "pred_count": pred_count,
            "median_gt_width": median_w,
            "tp": sum(v["tp"] for v in stat.values()),
            "fp": sum(v["fp"] for v in stat.values()),
            "fn": sum(v["fn"] for v in stat.values()),
            "stats": {int(k): v for k, v in stat.items()},
        }
        if args.task == "updown":
            gt_up, pred_up = int((gt_cls == 0).sum()), int((pr_cls == 0).sum())
            rec.update({
                "gt_up": gt_up,
                "pred_up": pred_up,
                "rate_abs_err": abs(pred_up / max(pred_count, 1) - gt_up / max(gt_count, 1)),
            })
        records.append(rec)

    # 分桶
    bright = np.array([r["brightness"] for r in records])
    width = np.array([r["median_gt_width"] for r in records])
    count = np.array([r["gt_count"] for r in records])
    b_q1, b_q2 = np.percentile(bright, [33, 66])
    buckets = {
        "亮度-暗": bright <= b_q1,
        "亮度-中": (bright > b_q1) & (bright <= b_q2),
        "亮度-亮": bright > b_q2,
        "尺度-小(<16px)": width < 16,
        "尺度-中(16-32px)": (width >= 16) & (width <= 32),
        "尺度-大(>32px)": width > 32,
        "密度-低(<20人)": count < 20,
        "密度-中(20-45人)": (count >= 20) & (count <= 45),
        "密度-高(>45人)": count > 45,
    }

    rng = np.random.default_rng(EVAL_SEED)

    def bootstrap_ci(indices: list[int]) -> dict:
        """按图重采样，给出人数 MAE / RMSE、F1、抬头率 MAE 的 95% 置信区间。"""
        n = len(indices)
        abs_err = np.array([abs(records[i]["pred_count"] - records[i]["gt_count"]) for i in indices], dtype=float)
        sq_err = np.array([(records[i]["pred_count"] - records[i]["gt_count"]) ** 2 for i in indices], dtype=float)
        tp = np.array([records[i]["tp"] for i in indices], dtype=float)
        fp = np.array([records[i]["fp"] for i in indices], dtype=float)
        fn = np.array([records[i]["fn"] for i in indices], dtype=float)
        samples = rng.integers(0, n, size=(EVAL_BOOTSTRAP, n))

        def ci(values: np.ndarray) -> list[float]:
            lo, hi = np.percentile(values, [2.5, 97.5])
            return [float(lo), float(hi)]

        s_tp, s_fp, s_fn = tp[samples].sum(1), fp[samples].sum(1), fn[samples].sum(1)
        prec = np.divide(s_tp, s_tp + s_fp, out=np.zeros_like(s_tp), where=(s_tp + s_fp) > 0)
        rec = np.divide(s_tp, s_tp + s_fn, out=np.zeros_like(s_tp), where=(s_tp + s_fn) > 0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(s_tp), where=(prec + rec) > 0)
        out = {
            "count_mae": ci(abs_err[samples].mean(1)),
            "count_rmse": ci(np.sqrt(sq_err[samples].mean(1))),
            "f1": ci(f1),
        }
        if args.task == "updown":
            rate_err = np.array([records[i]["rate_abs_err"] for i in indices], dtype=float)
            out["head_up_rate_mae"] = ci(rate_err[samples].mean(1))
        return out

    def agg(indices: list[int]) -> dict:
        tp = fp = fn = 0
        for i in indices:
            tp += records[i]["tp"]
            fp += records[i]["fp"]
            fn += records[i]["fn"]
        out = prf(tp, fp, fn)
        if indices:
            out["count_mae"] = float(np.mean([abs(records[i]["pred_count"] - records[i]["gt_count"]) for i in indices]))
            out["count_rmse"] = float(np.sqrt(np.mean([(records[i]["pred_count"] - records[i]["gt_count"]) ** 2 for i in indices])))
            if args.task == "updown":
                out["head_up_rate_mae"] = float(np.mean([records[i]["rate_abs_err"] for i in indices]))
            out["ci"] = bootstrap_ci(indices)
        out["images"] = len(indices)
        return out

    all_idx = list(range(len(records)))
    for r in records:
        c = r["gt_count"]
        r["density"] = "低" if c < 20 else ("中" if c <= 45 else "高")
    report["overall_match"] = agg(all_idx)
    report["buckets"] = {name: agg([i for i in all_idx if mask[i]]) for name, mask in buckets.items()}
    report["per_image"] = records[:0]        # 逐图明细过大，默认不落盘（需要时用 --dump-per-image 导出 CSV）

    stem = args.name or args.task
    json_path = out_dir / f"{stem}_metrics.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.dump_per_image:
        fields = ["image", "density", "brightness", "median_gt_width", "gt_count", "pred_count",
                  "count_abs_err", "tp", "fp", "fn"]
        if args.task == "updown":
            fields += ["gt_up", "pred_up", "rate_abs_err"]
        csv_path = out_dir / f"{stem}_per_image.csv"
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for r in records:
                row = dict(r)
                row["count_abs_err"] = abs(r["pred_count"] - r["gt_count"])
                writer.writerow(row)
        print(f"逐图明细已写入：{csv_path}")

    print("\n=== 分场景分析（IoU=0.5 匹配；方括号内为 bootstrap 95% 置信区间）===")
    header = f"{'场景':18s} {'图数':>5s} {'P':>7s} {'R':>7s} {'F1':>7s} {'人数MAE [95%CI]':>24s}"
    if args.task == "updown":
        header += f" {'抬头率MAE [95%CI]':>26s}"
    print(header)
    for name, m in [("全部", report["overall_match"])] + list(report["buckets"].items()):
        ci = m.get("ci", {})
        c_mae = ci.get("count_mae", [0.0, 0.0])
        line = (f"{name:18s} {m['images']:5d} {m['precision']:7.4f} {m['recall']:7.4f} "
                f"{m['f1']:7.4f} {m.get('count_mae', 0):6.2f} [{c_mae[0]:5.2f},{c_mae[1]:5.2f}]")
        if args.task == "updown":
            r_mae = ci.get("head_up_rate_mae", [0.0, 0.0])
            line += f" {m.get('head_up_rate_mae', 0):8.4f} [{r_mae[0]:6.4f},{r_mae[1]:6.4f}]"
        print(line)
    print(f"\n指标已写入：{json_path}")


if __name__ == "__main__":
    main()
