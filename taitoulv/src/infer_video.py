# -*- coding: utf-8 -*-
"""视频检测：逐帧检测 + ByteTrack 去重，输出标注视频与统计 JSON。

用法：
    python -m src.infer_video --source class.mp4 --mode yolo2 --expected 60
    python -m src.infer_video --source class.mp4 --mode pose --stride 2   # 隔帧处理提速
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
    parser = argparse.ArgumentParser(description="视频检测")
    parser.add_argument("--source", required=True, help="视频路径")
    parser.add_argument("--mode", default="yolo2", choices=["yolo2", "pose"])
    parser.add_argument("--conf", type=float, default=CONF_THR)
    parser.add_argument("--imgsz", type=int, default=IMGSZ)
    parser.add_argument("--expected", type=int, default=EXPECTED_STUDENTS, help="应到人数")
    parser.add_argument("--stride", type=int, default=1, help="每隔多少帧处理一帧")
    parser.add_argument("--pose-interval", type=int, default=1,
                        help="pose 模式下每隔多少帧重新估一次姿态（其余帧复用轨迹上一次的标签）")
    parser.add_argument("--no-track", action="store_true", help="关闭 ByteTrack 去重")
    parser.add_argument("--show", action="store_true", help="实时弹窗显示")
    parser.add_argument("--out", type=Path, default=None, help="输出视频路径")
    args = parser.parse_args()

    patch_cv2()
    pipeline = HeadUpPipeline(mode=args.mode, conf=args.conf, imgsz=args.imgsz,
                              pose_interval=args.pose_interval)
    stem = Path(args.source).stem
    out_video = args.out or (OUTPUTS_DIR / "infer_video" / f"{stem}_{args.mode}.mp4")
    summary = run_stream(
        source=args.source,
        pipeline=pipeline,
        out_video=out_video,
        show=args.show,
        track=not args.no_track,
        expected=args.expected,
        frame_stride=args.stride,
        save_json=out_video.with_suffix(".json"),
    )
    summary.pop("history", None)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"标注视频：{out_video}")


if __name__ == "__main__":
    main()
