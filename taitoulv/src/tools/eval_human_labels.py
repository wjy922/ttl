# -*- coding: utf-8 -*-
"""用人工标注集评估「伪标签规则」与「训练好的两类模型」。

为什么需要这个工具：
    SCUT_HEAD 没有 up / no_up 真值，伪标签本身无法自证对错。
    这里用 outputs/review/human_labels.csv（人工看图标注的抽样集）作为真值，
    一方面标定 6DRepNet 的阈值，另一方面给两类模型一个真实的准确率。

评估内容：
    1) 人工标注分布：有多少头部根本无法判断（背面 / 纯头顶视角）；
    2) 当前 config 阈值下伪标签的准确率与混淆矩阵；
    3) 阈值网格搜索（pitch / yaw / roll 阈值），给出最优组合；
    4) Haar 人脸检测「闸门」：检测不到人脸的头部视为 unknown，
       看它能否识别出人工标为 unknown 的样本；
    5) 可选 --model：两类 YOLO 模型在同一批头部上的准确率。

用法：
    python -m src.tools.eval_human_labels
    python -m src.tools.eval_human_labels --model weights/updown_yolo11n.pt
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import binomtest

from src.config import (
    CONF_THR,
    IMGSZ,
    IOU_THR,
    MIN_HEAD_SIZE_FOR_POSE,
    OUTPUTS_DIR,
    PITCH_DOWN_MAX,
    PITCH_DOWN_SIGN,
    REVIEW_DIR,
    ROLL_MAX,
    YOLO_HEAD_ROOT,
    YAW_MAX,
)
from src.models.head_pose import HeadPoseEstimator
from src.utils.cv_io import imread, patch_cv2


def load_rows(csv_path: Path) -> list[dict]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["box"] = np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")], dtype=np.float32)
        r["size"] = float(r["size"])
    return rows


def judge(angles: np.ndarray, pitch_max: float, yaw_max: float, roll_max: float,
          sign: float = PITCH_DOWN_SIGN) -> list[str]:
    """按给定阈值把 (N,3) 欧拉角判成 up / no_up。"""
    out = []
    for p, y, r in angles:
        pd = sign * p
        out.append("no_up" if (pd > pitch_max or abs(y) > yaw_max or abs(r) > roll_max) else "up")
    return out


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    """二项比例的 Wilson 95% 置信区间（样本量小时比正态近似可靠）。"""
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def mcnemar(pred_a: list[str], pred_b: list[str], truth: list[str]) -> dict:
    """McNemar 检验：A、B 在同一批样本上的准确率差异是否显著。

    只看两者判断不一致的样本：b = A 对 B 错，c = A 错 B 对，
    对 b/(b+c) 做精确二项检验（p=0.5）。两者都对或都错的样本不影响结果。
    """
    b = sum(1 for pa, pb, t in zip(pred_a, pred_b, truth) if pa == t and pb != t)
    c = sum(1 for pa, pb, t in zip(pred_a, pred_b, truth) if pa != t and pb == t)
    p = float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
    return {"a_only_correct": b, "b_only_correct": c, "p": p}


def metrics(pred: list[str], truth: list[str]) -> dict:
    """二分类指标（up 为正类）。"""
    tp = sum(1 for p, t in zip(pred, truth) if p == "up" and t == "up")
    fp = sum(1 for p, t in zip(pred, truth) if p == "up" and t == "no_up")
    fn = sum(1 for p, t in zip(pred, truth) if p == "no_up" and t == "up")
    tn = sum(1 for p, t in zip(pred, truth) if p == "no_up" and t == "no_up")
    acc = (tp + tn) / max(len(pred), 1)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"n": len(pred), "acc": acc, "acc_ci": wilson_ci(tp + tn, len(pred)),
            "precision_up": prec, "recall_up": rec, "f1_up": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def iou_one(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def region_crop(img: np.ndarray, box: np.ndarray, w_frac: float, y0: float, y1: float) -> np.ndarray:
    """按比例从头部框内取子区域：水平居中取 w_frac 宽，垂直取 y0~y1（相对框高）。"""
    h, w = img.shape[:2]
    bx1, by1, bx2, by2 = box
    bw, bh = bx2 - bx1, by2 - by1
    cx = (bx1 + bx2) / 2
    xa, xb = int(max(0, cx - bw * w_frac / 2)), int(min(w, cx + bw * w_frac / 2))
    ya, yb = int(max(0, by1 + bh * y0)), int(min(h, by1 + bh * y1))
    if xb - xa < 2 or yb - ya < 2:
        return np.zeros((2, 2, 3), dtype=np.uint8)
    return img[ya:yb, xa:xb]


def auc_score(scores: np.ndarray, pos: np.ndarray) -> float:
    """Mann-Whitney 形式的 AUC（并列取平均秩）；pos 为布尔数组，True 表示 up。"""
    if pos.sum() == 0 or (~pos).sum() == 0:
        return float("nan")
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + 1 + j + 1) / 2      # 并列取平均秩
        i = j + 1
    n_pos = int(pos.sum())
    n_neg = len(pos) - n_pos
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> None:
    parser = argparse.ArgumentParser(description="人工标注集评估")
    parser.add_argument("--csv", default=str(REVIEW_DIR / "human_labels.csv"))
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default=None, help="6DRepNet 推理设备，如 cpu / cuda:0，默认自动")
    parser.add_argument("--model", default=None, help="两类 YOLO 权重，评估模型在人工标注集上的表现")
    args = parser.parse_args()

    patch_cv2()
    rows = load_rows(Path(args.csv))
    print(f"人工标注样本：{len(rows)}  分布：{dict(Counter(r['label'] for r in rows))}")

    # ---- 6DRepNet 预测 ----
    est = HeadPoseEstimator(batch_size=args.batch, device=args.device)
    by_image: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_image[r["image"]].append(r)

    for image, items in by_image.items():
        img = imread(YOLO_HEAD_ROOT / "images" / items[0]["split"] / image)
        boxes = np.stack([it["box"] for it in items])
        crops = est.crop_heads(img, boxes)
        angles = est.predict(crops)
        for it, c, a in zip(items, crops, angles):
            it["angles"] = a
            it["crop"] = c

    angles = np.stack([r["angles"] for r in rows])
    truth_all = [r["label"] for r in rows]
    labeled_idx = [i for i, t in enumerate(truth_all) if t in ("up", "no_up")]
    print(f"可判定样本：{len(labeled_idx)}（占 {len(labeled_idx) / len(rows) * 100:.1f}%），"
          f"其余为人工无法判断（背面 / 纯头顶 / 模糊）")

    report: dict = {
        "n_total": len(rows),
        "human_distribution": dict(Counter(truth_all)),
        "judgeable_rate": len(labeled_idx) / len(rows),
        "config": {"pitch_down_max": PITCH_DOWN_MAX, "yaw_max": YAW_MAX, "roll_max": ROLL_MAX,
                   "pitch_down_sign": PITCH_DOWN_SIGN, "min_head_size_for_pose": MIN_HEAD_SIZE_FOR_POSE},
    }

    # ---- 2) 当前配置下的伪标签质量 ----
    pred_all = judge(angles, PITCH_DOWN_MAX, YAW_MAX, ROLL_MAX)
    m = metrics([pred_all[i] for i in labeled_idx], [truth_all[i] for i in labeled_idx])
    print(f"\n[当前阈值] pitch>{PITCH_DOWN_MAX} / |yaw|>{YAW_MAX} / |roll|>{ROLL_MAX}")
    print(f"  准确率={m['acc'] * 100:.1f}%  95%CI=[{m['acc_ci'][0] * 100:.1f}%, {m['acc_ci'][1] * 100:.1f}%]  "
          f"up 精确率={m['precision_up'] * 100:.1f}%  "
          f"up 召回率={m['recall_up'] * 100:.1f}%  F1={m['f1_up'] * 100:.1f}%")
    print(f"  混淆矩阵：TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']}")
    report["current_threshold"] = m

    # 分尺寸看准确率
    size_report = {}
    for lo, hi, name in [(0, 28, "<28px"), (28, 40, "28-40px"), (40, 999, ">=40px")]:
        idx = [i for i in labeled_idx if lo <= rows[i]["size"] < hi]
        if not idx:
            continue
        mm = metrics([pred_all[i] for i in idx], [truth_all[i] for i in idx])
        size_report[name] = mm
        print(f"  {name:8s} n={mm['n']:3d} 准确率={mm['acc'] * 100:.1f}%  up 召回={mm['recall_up'] * 100:.1f}%")
    report["by_size"] = size_report

    # ---- 3) 阈值网格搜索 ----
    best = None
    grid = []
    for pm in [5, 10, 15, 20, 25, 30, 35, 40]:
        for ym in [30, 45, 60, 90]:
            for rm in [30, 45, 90]:
                p = judge(angles, pm, ym, rm)
                mm = metrics([p[i] for i in labeled_idx], [truth_all[i] for i in labeled_idx])
                grid.append({"pitch_max": pm, "yaw_max": ym, "roll_max": rm, **mm})
                if best is None or mm["acc"] > best["acc"]:
                    best = grid[-1]
    print(f"\n[网格搜索最优] pitch>{best['pitch_max']} |yaw|>{best['yaw_max']} |roll|>{best['roll_max']}"
          f" → 准确率={best['acc'] * 100:.1f}%  up 精确率={best['precision_up'] * 100:.1f}%"
          f"  up 召回率={best['recall_up'] * 100:.1f}%")
    report["grid_best"] = best
    report["grid"] = grid

    # ---- 4) Haar 人脸闸门 ----
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    has_face = []
    for r in rows:
        crop = cv2.resize(r["crop"], (160, 160), interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(24, 24))
        has_face.append(len(faces) > 0)
    has_face = np.array(has_face)

    unk = np.array([t == "unknown" for t in truth_all])
    print(f"\n[Haar 人脸闸门] 检出人脸比例={has_face.mean() * 100:.1f}%")
    print(f"  人工标 unknown 的样本中无脸的占 {float((~has_face & unk).sum() / max(unk.sum(), 1)) * 100:.1f}%")
    print(f"  人工可判定的样本中无脸的占 {float((~has_face & ~unk).sum() / max((~unk).sum(), 1)) * 100:.1f}%")
    report["haar_gate"] = {
        "face_rate": float(has_face.mean()),
        "no_face_rate_in_human_unknown": float((~has_face & unk).sum() / max(unk.sum(), 1)),
        "no_face_rate_in_human_judgeable": float((~has_face & ~unk).sum() / max((~unk).sum(), 1)),
    }

    # 只保留"检出人脸"的样本再评估一次
    idx2 = [i for i in labeled_idx if has_face[i]]
    if idx2:
        mm = metrics([pred_all[i] for i in idx2], [truth_all[i] for i in idx2])
        print(f"  仅在检出人脸的样本上：n={mm['n']} 准确率={mm['acc'] * 100:.1f}% "
              f"up 精确率={mm['precision_up'] * 100:.1f}% up 召回率={mm['recall_up'] * 100:.1f}%")
        report["current_threshold_with_face_gate"] = mm

    # ---- 5) 两类模型评估 ----
    if args.model:
        from ultralytics import YOLO

        model = YOLO(args.model)
        names = model.names
        hit_pred: dict[int, str] = {}
        for image, items in by_image.items():
            img = imread(YOLO_HEAD_ROOT / "images" / items[0]["split"] / image)
            res = model.predict(img, conf=CONF_THR, iou=IOU_THR, imgsz=IMGSZ, verbose=False)[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            pboxes = res.boxes.xyxy.cpu().numpy()
            pcls = res.boxes.cls.cpu().numpy().astype(int)
            for it in items:
                ious = [iou_one(it["box"], pb) for pb in pboxes]
                if not ious:
                    continue
                k = int(np.argmax(ious))
                if ious[k] >= 0.5:
                    hit_pred[int(it["id"])] = names[int(pcls[k])]

        idx3 = [i for i in labeled_idx if int(rows[i]["id"]) in hit_pred]
        if idx3:
            mm = metrics([hit_pred[int(rows[i]["id"])] for i in idx3],
                         [truth_all[i] for i in idx3])
            print(f"\n[两类模型 {args.model}] 命中 {len(idx3)}/{len(labeled_idx)} 个可判定样本")
            print(f"  准确率={mm['acc'] * 100:.1f}%  up 精确率={mm['precision_up'] * 100:.1f}%  "
                  f"up 召回率={mm['recall_up'] * 100:.1f}%  F1={mm['f1_up'] * 100:.1f}%")
            print(f"  混淆矩阵：TP={mm['tp']} FP={mm['fp']} FN={mm['fn']} TN={mm['tn']}")
            report["model"] = {"weight": args.model, "matched": len(idx3), **mm}
        else:
            print("\n[两类模型] 没有匹配到任何人工标注框")

    # ---- 6) 角度本身还有没有区分度（AUC）----
    # 对 up 而言，三个角度都应该偏小：pitch_down 小、|yaw| 小、|roll| 小。
    # 因此 AUC 明显小于 0.5 才说明角度有区分度；接近 0.5 等于随机猜测。
    pos = np.array([truth_all[i] == "up" for i in labeled_idx])
    strategies = {
        "整个头部(外扩1.15)": None,
        "脸部区域(下70%宽,25%~95%高)": (0.70, 0.25, 0.95),
        "中心区域(80%宽,15%~95%高)": (0.80, 0.15, 0.95),
    }
    auc_report = {}
    print("\n[角度区分度 AUC]（up 为正类，期望 AUC 明显 < 0.5）")
    print(f"  {'裁剪策略':28s} {'pitch_down':>10s} {'|yaw|':>8s} {'|roll|':>8s}")
    for name, spec in strategies.items():
        if spec is None:
            ang = angles
        else:
            crop_map: dict[int, np.ndarray] = {}
            for image, items in by_image.items():
                img = imread(YOLO_HEAD_ROOT / "images" / items[0]["split"] / image)
                for it in items:
                    crop_map[int(it["id"])] = region_crop(img, it["box"], *spec)
            ang = est.predict([crop_map[int(r["id"])] for r in rows])
        sub = ang[labeled_idx]
        entry = {
            "auc_pitch_down": auc_score(PITCH_DOWN_SIGN * sub[:, 0], pos),
            "auc_abs_yaw": auc_score(np.abs(sub[:, 1]), pos),
            "auc_abs_roll": auc_score(np.abs(sub[:, 2]), pos),
            "up_pitch_down_p50": float(np.median((PITCH_DOWN_SIGN * sub[:, 0])[pos])),
            "no_up_pitch_down_p50": float(np.median((PITCH_DOWN_SIGN * sub[:, 0])[~pos])),
            "up_abs_yaw_p50": float(np.median(np.abs(sub[pos, 1]))),
        }
        auc_report[name] = entry
        print(f"  {name:28s} {entry['auc_pitch_down']:10.3f} {entry['auc_abs_yaw']:8.3f} "
              f"{entry['auc_abs_roll']:8.3f}")
    report["auc"] = auc_report

    # ---- 7) 配对检验：规则 / 两类模型 / 多数类基线 ----
    judgeable_truth = [truth_all[i] for i in labeled_idx]
    rule_pred = [pred_all[i] for i in labeled_idx]
    base_pred = ["no_up"] * len(labeled_idx)
    report["mcnemar"] = {"规则 vs 多数类基线": mcnemar(rule_pred, base_pred, judgeable_truth)}
    if args.model:
        hit_idx = [i for i in labeled_idx if int(rows[i]["id"]) in hit_pred]
        model_pred = [hit_pred[int(rows[i]["id"])] for i in hit_idx]
        sub_truth = [truth_all[i] for i in hit_idx]
        report["mcnemar"]["两类模型 vs 多数类基线"] = mcnemar(model_pred, ["no_up"] * len(hit_idx), sub_truth)
        report["mcnemar"]["两类模型 vs 规则"] = mcnemar(model_pred, [pred_all[i] for i in hit_idx], sub_truth)
    print("\n[McNemar 配对检验]（A vs B：只统计两者判断不一致的样本）")
    for name, r in report["mcnemar"].items():
        print(f"  {name:22s} A独对={r['a_only_correct']:3d} B独对={r['b_only_correct']:3d} p={r['p']:.4f}")

    # ---- 8) 逐样本预测落盘 ----
    pred_csv = OUTPUTS_DIR / "analysis" / "human_preds.csv"
    pred_csv.parent.mkdir(parents=True, exist_ok=True)
    with pred_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "image", "size", "truth", "pred_rule", "pred_model"])
        for i, r in enumerate(rows):
            writer.writerow([r["id"], r["image"], r["size"], truth_all[i], pred_all[i],
                             hit_pred.get(int(r["id"]), "") if args.model else ""])
    print(f"逐样本预测已写入：{pred_csv}")

    out_path = OUTPUTS_DIR / "analysis" / "human_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入：{out_path}")


if __name__ == "__main__":
    main()
