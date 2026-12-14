# -*- coding: utf-8 -*-
"""实时检测：摄像头（或 RTSP 流）逐帧检测 + ByteTrack 去重。

用法：
    python -m src.infer_camera --cam 0 --mode yolo2 --show
    python -m src.infer_camera --cam "rtsp://..." --mode pose --stride 2

按 q 退出；退出时打印并保存统计结果。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import CONF_THR, EXPECTED_STUDENTS, IMGSZ, OUTPUTS_DIR
from src.core.pipeline import HeadUpPipeline
from src.core.runner import run_stream
from src.utils.cv_io import patch_cv2


def main() -> None:
    parser = argparse.ArgumentParser(description="实时摄像头检测")
    parser.add_argument("--cam", default="0", help="摄像头编号或视频流地址")
    parser.add_argument("--mode", default="yolo2", choices=["yolo2", "pose"])
    parser.add_argument("--conf", type=float, default=CONF_THR)
    parser.add_argument("--imgsz", type=int, default=IMGSZ)
    parser.add_argument("--expected", type=int, default=EXPECTED_STUDENTS, help="应到人数")
    parser.add_argument("--stride", type=int, default=1, help="每隔多少帧处理一帧")
    parser.add_argument("--max-frames", type=int, default=None, help="最多处理多少帧后自动退出")
    parser.add_argument("--no-track", action="store_true", help="关闭 ByteTrack 去重")
    parser.add_argument("--show", action="store_true", help="弹窗显示（默认不显示，仅统计）")
    parser.add_argument("--record", action="store_true", help="同时把标注结果录成视频")
    args = parser.parse_args()

    patch_cv2()
    source: str | int = int(args.cam) if args.cam.isdigit() else args.cam
    pipeline = HeadUpPipeline(mode=args.mode, conf=args.conf, imgsz=args.imgsz)

    out_video = (OUTPUTS_DIR / "infer_camera" / "camera.mp4") if args.record else None
    summary = run_stream(
        source=source,
        pipeline=pipeline,
        out_video=out_video,
        show=args.show,
        track=not args.no_track,
        expected=args.expected,
        frame_stride=args.stride,
        max_frames=args.max_frames,
        save_json=OUTPUTS_DIR / "infer_camera" / "summary.json",
    )
    summary.pop("history", None)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
