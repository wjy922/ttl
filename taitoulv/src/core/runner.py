# -*- coding: utf-8 -*-
"""视频 / 摄像头统一处理流程：逐帧检测 → ByteTrack 去重 → 统计 → 写视频。

图片、视频、实时三种检测共用这里的逻辑，保证统计口径一致。
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from src.config import EXPECTED_STUDENTS, OUTPUTS_DIR, TRACK_MIN_FRAMES
from src.core.pipeline import HeadUpPipeline
from src.core.stats import HeadUpStats


def run_stream(
    source: str | int,
    pipeline: HeadUpPipeline,
    out_video: Path | None = None,
    show: bool = False,
    track: bool = True,
    expected: int = EXPECTED_STUDENTS,
    max_frames: int | None = None,
    frame_stride: int = 1,
    save_json: Path | None = None,
) -> dict:
    """处理视频流或摄像头。

    参数：
        source       视频路径或摄像头编号（int）
        out_video    结果视频保存路径（None 表示不保存）
        show         是否弹窗实时显示（按 q 退出）
        track        是否启用 ByteTrack 去重
        expected     应到人数，用于计算到课率
        frame_stride 每隔多少帧处理一帧（>1 可加速，统计按处理帧计）
    返回：
        统计汇总字典（含逐帧序列）
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频源：{source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    tmp_video = None
    if out_video is not None:
        out_video.parent.mkdir(parents=True, exist_ok=True)
        # VideoWriter 对中文路径不稳定，先写到 ASCII 临时文件再移动
        tmp_video = Path(tempfile.gettempdir()) / f"headup_{int(time.time())}.mp4"
        writer = cv2.VideoWriter(str(tmp_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError("无法创建视频写入器")

    stats = HeadUpStats(expected=expected, min_frames=TRACK_MIN_FRAMES)
    idx = 0
    processed = 0
    t0 = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % frame_stride != 0:
                idx += 1
                continue

            result = pipeline.process(frame, track=track, frame_index=idx)
            stats.update(result.labels, result.track_ids, frame_index=idx)
            annotated = pipeline.annotate(frame, result, stats)

            if writer is not None:
                writer.write(annotated)
            if show:
                cv2.imshow("Head-Up Rate", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            processed += 1
            idx += 1
            if max_frames and processed >= max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    if tmp_video is not None and tmp_video.exists():
        shutil.move(str(tmp_video), str(out_video))

    summary = stats.summary()
    summary.update({
        "source": str(source),
        "processed_frames": processed,
        "elapsed_sec": round(time.time() - t0, 2),
        "fps": round(processed / max(time.time() - t0, 1e-6), 2),
        "out_video": str(out_video) if out_video else None,
        "history": stats.history,
    })
    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def process_image(
    image: np.ndarray,
    pipeline: HeadUpPipeline,
    expected: int = EXPECTED_STUDENTS,
) -> tuple[np.ndarray, dict]:
    """单张图片检测，返回 (标注后的图, 统计字典)。图片模式不做去重。"""
    result = pipeline.process(image, track=False)
    stats = HeadUpStats(expected=expected, min_frames=1)
    stats.update(result.labels, None, frame_index=0)
    annotated = pipeline.annotate(image, result, stats)
    summary = stats.summary()
    summary["detections"] = [
        {"box": [float(v) for v in result.boxes[i]], "label": result.labels[i], "conf": float(result.confs[i])}
        for i in range(len(result))
    ]
    return annotated, summary


__all__ = ["run_stream", "process_image", "OUTPUTS_DIR"]
