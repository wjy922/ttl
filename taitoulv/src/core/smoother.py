# -*- coding: utf-8 -*-
"""按 track_id 的姿态时序平滑与阈值滞回。

为什么需要：
    6DRepNet 在小头部上的角度误差以随机误差为主（28px 时 pitch MAE 约 23°），
    逐帧独立判阈值会让同一个人的标签在 up / no_up 之间来回闪烁。
    这里对同一 track_id 的角度做指数滑动平均（随机误差随帧数按 1/√N 下降），
    并给阈值加滞回：已经判为 no_up 的目标，角度要回到阈值以下
    POSE_HYSTERESIS 度才会改判 up。

没有 track_id（图片模式）时不做平滑，直接按当前阈值判定。
"""
from __future__ import annotations

import numpy as np

from src.config import POSE_HYSTERESIS, POSE_SMOOTH_ALPHA
from src.models.head_pose import judge_pose


class PoseSmoother:
    """按 track_id 维护平滑后的角度与上一次的标签。"""

    def __init__(self, alpha: float = POSE_SMOOTH_ALPHA, margin: float = POSE_HYSTERESIS):
        self.alpha = alpha
        self.margin = margin
        self._angles: dict[int, np.ndarray] = {}
        self._labels: dict[int, str] = {}

    def has(self, tid: int) -> bool:
        """该轨迹是否已有缓存标签。"""
        return tid in self._labels

    def label(self, tid: int) -> str:
        """该轨迹最近一次的标签。"""
        return self._labels[tid]

    def angles(self, tid: int) -> np.ndarray:
        """该轨迹最近一次平滑后的角度。"""
        return self._angles[tid]

    def step(self, track_ids: list[int] | None, angles: np.ndarray) -> list[str]:
        """对一批角度做平滑 + 滞回判定，返回与输入一一对应的标签列表。"""
        labels = []
        for i, a in enumerate(angles):
            tid = None if track_ids is None else track_ids[i]
            if tid is None or tid < 0:
                labels.append(judge_pose(float(a[0]), float(a[1]), float(a[2]))[0])
                continue

            tid = int(tid)
            prev = self._angles.get(tid)
            cur = a if prev is None else self.alpha * a + (1.0 - self.alpha) * prev
            self._angles[tid] = np.asarray(cur, dtype=np.float32)
            relax = self.margin if self._labels.get(tid) == "no_up" else 0.0
            label, _ = judge_pose(float(cur[0]), float(cur[1]), float(cur[2]), relax=relax)
            self._labels[tid] = label
            labels.append(label)
        return labels

    def reset(self) -> None:
        """清空缓存（切换视频 / 摄像头时调用）。"""
        self._angles.clear()
        self._labels.clear()
