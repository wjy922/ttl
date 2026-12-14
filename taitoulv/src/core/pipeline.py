# -*- coding: utf-8 -*-
"""检测管线：单类头部检测（YOLO11n）+ 抬头判定 + ByteTrack 去重。

两种工作模式，检测都交给单类头部模型（到课人数以它为准），区别只在怎么判抬头：
    * "yolo2"：整帧再跑一次两类权重（0=up, 1=no_up），按 IoU 匹配到头部框，速度最快。
    * "pose" ：对已检出的头部 crop 用 6DRepNet 估欧拉角再判阈值，
               可解释性更强，也用于生成伪标签。

检测逻辑（与大纲一致）：
    up    → 绿色框 + "抬头"
    no_up → 红色框 + "违规"提示
    unknown（头部过小 / 判定不可靠）→ 灰色框 + "未知"
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.config import (
    CLS_CONF_THR,
    CLS_MATCH_IOU,
    CONF_THR,
    HEAD_WEIGHT,
    IMGSZ,
    IOU_THR,
    MAX_DET,
    ROOT,
    UPDOWN_WEIGHT,
)
from src.core.detect import detect_heads, iou_matrix
from src.core.smoother import PoseSmoother
from src.core.stats import HeadUpStats
from src.models.head_pose import HeadPoseEstimator, boxes_too_small
from src.utils.draw import draw_panel, draw_text

TRACKER_CFG = ROOT / "configs" / "bytetrack.yaml"

# 颜色（BGR）
COLOR_UP = (0, 200, 0)
COLOR_NO_UP = (0, 0, 255)
COLOR_UNKNOWN = (160, 160, 160)


@dataclass
class FrameResult:
    """单帧检测结果。"""

    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    labels: list[str] = field(default_factory=list)
    confs: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    track_ids: list[int] | None = None
    angles: np.ndarray | None = None          # (N,3) pitch/yaw/roll，仅 pose 模式

    def __len__(self) -> int:
        return len(self.labels)


class HeadUpPipeline:
    """抬头率检测管线。"""

    def __init__(
        self,
        mode: str = "yolo2",
        device: str | None = None,
        conf: float = CONF_THR,
        imgsz: int = IMGSZ,
        iou: float = IOU_THR,
        pose_batch: int = 64,
        pose_interval: int = 1,
        tile: int = 1,
    ):
        if mode not in ("yolo2", "pose"):
            raise ValueError("mode 只能是 'yolo2' 或 'pose'")
        self.mode = mode
        self.conf = conf
        self.imgsz = imgsz
        self.iou = iou
        self.device = device
        self.tile = tile
        self.pose_interval = max(1, int(pose_interval))
        self._pose: HeadPoseEstimator | None = None
        self._classifier = None
        self._pose_batch = pose_batch
        self._smoother = PoseSmoother()

        from ultralytics import YOLO

        if not Path(HEAD_WEIGHT).exists():
            raise FileNotFoundError(f"缺少权重文件：{HEAD_WEIGHT}，请先运行 src/train.py 训练")
        self.detector = YOLO(str(HEAD_WEIGHT))
        self.names = self.detector.names            # {0: 'head'}

    # ------------------------------------------------------------------
    @property
    def pose(self) -> HeadPoseEstimator:
        """惰性加载 6DRepNet（只有 pose 模式才会用到）。"""
        if self._pose is None:
            self._pose = HeadPoseEstimator(device=self.device, batch_size=self._pose_batch)
        return self._pose

    @property
    def classifier(self):
        """惰性加载两类模型（只有 yolo2 模式才会用到）。"""
        if self._classifier is None:
            if not Path(UPDOWN_WEIGHT).exists():
                raise FileNotFoundError(f"缺少权重文件：{UPDOWN_WEIGHT}，请先运行 src/train.py 训练")
            from ultralytics import YOLO

            self._classifier = YOLO(str(UPDOWN_WEIGHT))
        return self._classifier

    # ------------------------------------------------------------------
    def process(self, frame: np.ndarray, track: bool = False, persist: bool = True,
                frame_index: int | None = None) -> FrameResult:
        """对单帧做检测；track=True 时启用 ByteTrack 并返回 track_id。

        frame_index 只在 track=True 时有意义：pose 模式下每隔 pose_interval 帧
        才重新估一次姿态，其余帧复用该轨迹上一次的标签。
        """
        if track:
            if self.tile > 1:
                raise ValueError("切片推理（tile>1）不支持跟踪模式，请关闭跟踪或改用 tile=1")
            # ByteTrack：低分框阈值用于二次关联，配置见 configs/bytetrack.yaml
            res = self.detector.track(frame, persist=persist, tracker=str(TRACKER_CFG),
                                      conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                                      max_det=MAX_DET, verbose=False, device=self.device)[0]
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                return FrameResult(track_ids=[])
            xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
            confs = boxes.conf.cpu().numpy().astype(np.float32)
            ids = boxes.id.cpu().numpy().astype(int).tolist() if boxes.id is not None else None
        else:
            xyxy, confs, _ = detect_heads(self.detector, frame, conf=self.conf, iou=self.iou,
                                          imgsz=self.imgsz, tile=self.tile, max_det=MAX_DET,
                                          device=self.device)
            if len(xyxy) == 0:
                return FrameResult()
            ids = None

        if self.mode == "yolo2":
            return self._classify_frame(frame, xyxy, confs, ids)
        return self._judge_pose(frame, xyxy, confs, ids, frame_index if track else None)

    # ------------------------------------------------------------------
    def _classify_frame(self, frame: np.ndarray, xyxy: np.ndarray, confs: np.ndarray,
                        ids: list[int] | None) -> FrameResult:
        """yolo2 模式：整帧再跑一次两类模型，按 IoU 把 up / no_up 匹配到头部框。

        两类模型是在 1280 整帧的小头部上训练的，直接喂头部 crop 几乎检不出东西
        （实测 55 个 >=28px 的框只有 19 个拿到标签），所以保持整帧输入。
        到课人数始终以单类检测器的框为准；过小或没匹配上的框记为 unknown。
        """
        too_small = boxes_too_small(xyxy)
        labels = ["unknown"] * len(xyxy)
        res = self.classifier.predict(frame, conf=CLS_CONF_THR, iou=self.iou, imgsz=self.imgsz,
                                      max_det=MAX_DET, verbose=False, device=self.device)[0]
        if res.boxes is not None and len(res.boxes):
            names = self.classifier.names
            cls_boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            ious = iou_matrix(xyxy, cls_boxes)
            for i in range(len(xyxy)):
                if too_small[i]:
                    continue
                k = int(np.argmax(ious[i]))
                if ious[i, k] >= CLS_MATCH_IOU:
                    labels[i] = names[int(cls_ids[k])]
        return FrameResult(boxes=xyxy, labels=labels, confs=confs, track_ids=ids)

    # ------------------------------------------------------------------
    def _judge_pose(self, frame: np.ndarray, xyxy: np.ndarray, confs: np.ndarray,
                    ids: list[int] | None, frame_index: int | None) -> FrameResult:
        """pose 模式：裁头 → 6DRepNet → 时序平滑 + 滞回判定。"""
        too_small = boxes_too_small(xyxy)
        angles = np.zeros((len(xyxy), 3), dtype=np.float32)
        labels = ["unknown"] * len(xyxy)

        # 姿态隔帧：非姿态帧上，已有缓存标签的轨迹直接复用，不跑 6DRepNet
        skip_pose = (ids is not None and frame_index is not None
                     and self.pose_interval > 1 and frame_index % self.pose_interval != 0)
        todo = []
        for i in range(len(xyxy)):
            if too_small[i]:
                continue
            tid = ids[i] if ids is not None else None
            if skip_pose and tid is not None and self._smoother.has(int(tid)):
                labels[i] = self._smoother.label(int(tid))
                angles[i] = self._smoother.angles(int(tid))
            else:
                todo.append(i)

        if todo:
            crops = self.pose.crop_heads(frame, xyxy[todo])
            pred = self.pose.predict(crops)
            sub_ids = [ids[i] for i in todo] if ids is not None else None
            for i, label in zip(todo, self._smoother.step(sub_ids, pred)):
                labels[i] = label
            angles[todo] = pred

        return FrameResult(boxes=xyxy, labels=labels, confs=confs, track_ids=ids, angles=angles)

    # ------------------------------------------------------------------
    @staticmethod
    def annotate(frame: np.ndarray, result: FrameResult, stats: HeadUpStats | None = None,
                 show_angle: bool = False) -> np.ndarray:
        """按检测逻辑画框与文字，并叠加统计面板。"""
        out = frame.copy()
        for i in range(len(result)):
            x1, y1, x2, y2 = [int(v) for v in result.boxes[i]]
            label = result.labels[i]
            conf = float(result.confs[i])

            if label == "up":
                color, text = COLOR_UP, f"抬头 {conf:.2f}"
            elif label == "no_up":
                color, text = COLOR_NO_UP, f"违规 {conf:.2f}"
            else:
                color, text = COLOR_UNKNOWN, "未知"

            if result.track_ids is not None and i < len(result.track_ids):
                text = f"#{result.track_ids[i]} {text}"
            if show_angle and result.angles is not None:
                p, y, r = result.angles[i]
                text += f" P{p:+.0f} Y{y:+.0f} R{r:+.0f}"

            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            draw_text(out, text, (x1, max(0, y1 - 22)), color=(255, 255, 255), size=16, bg=color)

        if stats is not None:
            s = stats.summary()
            lines = [
                f"到课人数：{s['attend']} / 应到 {s['expected']}",
                f"到课率：{s['attend_rate'] * 100:.1f}%",
                f"抬头：{s['up']}  未抬头：{s['no_up']}  未知：{s['unknown']}",
                f"抬头率区间：{s['head_up_rate'] * 100:.1f}% ~ {s['head_up_rate_upper'] * 100:.1f}%",
                f"可判定覆盖率：{s['coverage'] * 100:.1f}%",
            ]
            draw_panel(out, lines)
        return out


__all__ = ["HeadUpPipeline", "FrameResult", "HeadUpStats"]
