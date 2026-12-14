# -*- coding: utf-8 -*-
"""6DRepNet 头部姿态估计封装。

作用：对"裁出来的头部小图"批量预测欧拉角 (pitch, yaw, roll)，
并按 config 中的阈值把角度换算成 up / no_up 判定。

注意：
    * 6DRepNet 官方代码使用扁平 import（from model import ...），
      这里把 third_party/6DRepNet 加入 sys.path 后按包方式导入。
    * 原始 predict() 一次只处理一张图，67k 个头部框逐张推理太慢，
      这里改成批量前向。
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from src.config import (
    MIN_HEAD_SIZE_FOR_POSE,
    PITCH_DOWN_MAX,
    PITCH_DOWN_SIGN,
    POSE_SIZE_BIAS,
    REP6D_DIR,
    REP6D_WEIGHT,
    ROLL_MAX,
    UNCERTAIN_MARGIN,
    YAW_MAX,
)

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_INPUT_SIZE = 224


class HeadPoseEstimator:
    """6DRepNet 批量推理器。"""

    def __init__(self, weight_path: Path = REP6D_WEIGHT, device: str | None = None, batch_size: int = 64):
        if not weight_path.exists():
            raise FileNotFoundError(f"缺少 6DRepNet 权重：{weight_path}")
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.batch_size = batch_size

        if str(REP6D_DIR) not in sys.path:
            sys.path.insert(0, str(REP6D_DIR))
        from sixdrepnet.regressor import SixDRepNet_Detector  # noqa: E402
        from sixdrepnet import utils as rep_utils               # noqa: E402

        self._rep_utils = rep_utils
        # gpu_id=-1 表示 CPU；权重从本地文件加载，不联网
        det = SixDRepNet_Detector(gpu_id=-1, dict_path=str(weight_path))
        self.model = det.model.to(self.device).eval()

    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, crops: list[np.ndarray], correct_bias: bool = True) -> np.ndarray:
        """对一批 BGR 头部小图预测欧拉角，返回 (N, 3) 的 [pitch, yaw, roll]（度）。

        correct_bias=True 时会按每张小图的尺寸减去 POSE_SIZE_BIAS 中的系统偏差，
        使远距离小目标与近距离目标的角度口径一致。
        """
        if not crops:
            return np.zeros((0, 3), dtype=np.float32)

        out = np.zeros((len(crops), 3), dtype=np.float32)
        for start in range(0, len(crops), self.batch_size):
            chunk = crops[start : start + self.batch_size]
            batch = np.stack([self._preprocess(c) for c in chunk])           # (B,3,224,224)
            tensor = torch.from_numpy(batch).to(self.device)
            rot = self.model(tensor)                                          # (B,3,3)
            euler = self._rep_utils.compute_euler_angles_from_rotation_matrices(rot)
            out[start : start + len(chunk)] = (euler.cpu().numpy() * 180.0 / np.pi).astype(np.float32)

        if correct_bias:
            sizes = np.array([min(c.shape[0], c.shape[1]) for c in crops], dtype=np.float32)
            out = out - size_bias(sizes)
        return out

    # ------------------------------------------------------------------
    @staticmethod
    def _preprocess(crop: np.ndarray) -> np.ndarray:
        """BGR 小图 → 224×224 归一化张量 (3,224,224)。"""
        img = cv2.resize(crop, (_INPUT_SIZE, _INPUT_SIZE), interpolation=cv2.INTER_CUBIC)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - _MEAN) / _STD
        return np.ascontiguousarray(img.transpose(2, 0, 1))

    # ------------------------------------------------------------------
    @staticmethod
    def crop_heads(image: np.ndarray, boxes: np.ndarray, expand: float = 1.15) -> list[np.ndarray]:
        """按框裁剪头部，expand 为外扩系数（略微放大以包含完整头部）。"""
        h, w = image.shape[:2]
        crops = []
        for x1, y1, x2, y2 in boxes:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            bw, bh = (x2 - x1) * expand, (y2 - y1) * expand
            xa, xb = int(max(0, cx - bw / 2)), int(min(w, cx + bw / 2))
            ya, yb = int(max(0, cy - bh / 2)), int(min(h, cy + bh / 2))
            if xb - xa < 2 or yb - ya < 2:
                crops.append(np.zeros((2, 2, 3), dtype=np.uint8))
            else:
                crops.append(image[ya:yb, xa:xb])
        return crops


def size_bias(sizes: np.ndarray) -> np.ndarray:
    """按头部尺寸插值返回 (N,3) 的系统偏差（度），用于去偏。

    尺寸超出实测范围时按最近的端点取值（>56px 视为无偏差）。
    """
    keys = np.array(sorted(POSE_SIZE_BIAS), dtype=np.float32)
    vals = np.array([POSE_SIZE_BIAS[int(k)] for k in keys], dtype=np.float32)
    s = np.clip(np.asarray(sizes, dtype=np.float32), keys[0], keys[-1])
    return np.stack([np.interp(s, keys, vals[:, i]) for i in range(3)], axis=1).astype(np.float32)


def judge_pose(pitch: float, yaw: float, roll: float, relax: float = 0.0) -> tuple[str, bool]:
    """按阈值把欧拉角换算成 up / no_up / unknown。

    返回 (标签, 是否需要人工复核)。
    规则：
        pitch_down = PITCH_DOWN_SIGN * pitch
        pitch_down > PITCH_DOWN_MAX      → 低头      → no_up
        |yaw|      > YAW_MAX             → 左右扭头  → no_up
        |roll|     > ROLL_MAX            → 严重歪头  → no_up
        其余                             → up
        落在任一阈值 ±UNCERTAIN_MARGIN 区间内 → 标记为需复核

    relax > 0 用于视频模式的阈值滞回：判 no_up 的阈值收紧 relax 度，
    也就是已经判为 no_up 的目标，角度要明显回到阈值以内才会改判 up，
    避免在阈值附近逐帧来回翻转。
    """
    pitch_down = PITCH_DOWN_SIGN * pitch
    margins = [
        abs(pitch_down - PITCH_DOWN_MAX),
        abs(abs(yaw) - YAW_MAX),
        abs(abs(roll) - ROLL_MAX),
    ]
    uncertain = min(margins) <= UNCERTAIN_MARGIN

    if (pitch_down > PITCH_DOWN_MAX - relax
            or abs(yaw) > YAW_MAX - relax
            or abs(roll) > ROLL_MAX - relax):
        return "no_up", uncertain
    return "up", uncertain


def boxes_too_small(boxes: np.ndarray) -> np.ndarray:
    """判断头部框是否过小（姿态估计不可靠），返回布尔数组。"""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=bool)
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    return (w < MIN_HEAD_SIZE_FOR_POSE) | (h < MIN_HEAD_SIZE_FOR_POSE)
