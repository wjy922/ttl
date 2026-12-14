# -*- coding: utf-8 -*-
"""头部检测的统一入口：整图推理或切片推理（tile）。

为什么切片：
    高密度场景（>45 人）的人数误差主要来自 NMS 合并与置信度阈值，
    而不是模型容量（换 YOLO11s 只把人数 MAE 从 3.74 降到 3.47）。
    把大图切成重叠块分别推理，相当于把远距离的小头部放大后再检测，
    最后用一次 NMS 去掉重叠块边界上的重复框。

限制：
    切片推理只用于不跟踪的场景（单图 / 离线统计）；
    跟踪模式需要整图坐标下连续稳定的检测框，tile>1 时不适用。
"""
from __future__ import annotations

import numpy as np
import torch
from torchvision.ops import nms

TILE_OVERLAP = 0.2      # 相邻切片的重叠比例


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: N×4, b: M×4 → N×M 的 IoU 矩阵。"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)


def tile_boxes(w: int, h: int, tile: int) -> list[tuple[int, int, int, int]]:
    """把 w×h 切成 tile×tile 个重叠块，返回 (x1, y1, x2, y2) 列表。"""
    if tile <= 1:
        return [(0, 0, w, h)]
    tw = int(round(w / tile / (1.0 - TILE_OVERLAP)))
    th = int(round(h / tile / (1.0 - TILE_OVERLAP)))
    xs = [min(i * (w // tile), w - tw) for i in range(tile)]
    ys = [min(i * (h // tile), h - th) for i in range(tile)]
    return [(x, y, x + tw, y + th) for y in ys for x in xs]


def detect_heads(
    model,
    img: np.ndarray,
    conf: float,
    iou: float,
    imgsz: int,
    tile: int = 1,
    max_det: int = 300,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """检测头部，返回 (boxes xyxy, confs, cls)，均按置信度降序排列。"""
    h, w = img.shape[:2]
    boxes, confs, clss = [], [], []
    for x1, y1, x2, y2 in tile_boxes(w, h, tile):
        res = model.predict(img[y1:y2, x1:x2], conf=conf, iou=iou, imgsz=imgsz,
                            max_det=max_det, device=device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue
        b = res.boxes.xyxy.cpu().numpy().astype(np.float32)
        b[:, [0, 2]] += x1
        b[:, [1, 3]] += y1
        boxes.append(b)
        confs.append(res.boxes.conf.cpu().numpy().astype(np.float32))
        clss.append(res.boxes.cls.cpu().numpy().astype(int))

    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), dtype=int)

    boxes = np.concatenate(boxes)
    confs = np.concatenate(confs)
    clss = np.concatenate(clss)

    if tile > 1:
        t_boxes = torch.from_numpy(boxes)
        t_confs = torch.from_numpy(confs)
        keep: list[int] = []
        for c in np.unique(clss):                      # 按类别分别做 NMS 合并
            idx = np.where(clss == c)[0]
            keep.extend(idx[nms(t_boxes[idx], t_confs[idx], iou).numpy()].tolist())
        keep = sorted(keep, key=lambda i: -float(confs[i]))[:max_det]
        boxes, confs, clss = boxes[keep], confs[keep], clss[keep]

    return boxes, confs, clss
