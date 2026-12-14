# -*- coding: utf-8 -*-
"""Flask 网页版：图片检测 / 视频检测 / 实时检测。

启动：
    python app.py                      # 默认 http://127.0.0.1:5000
    python app.py --host 0.0.0.0 --port 8000

接口：
    GET  /                      网页首页
    POST /api/image             上传图片检测
    POST /api/video             上传视频检测（ByteTrack 去重）
    GET  /api/camera/start      启动摄像头实时检测
    GET  /api/camera/stop       停止摄像头
    GET  /api/camera/stream     MJPEG 视频流
    GET  /api/camera/stats      实时统计
    GET  /files/<path>          访问检测结果文件
"""
from __future__ import annotations

import argparse
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

from src.config import CONF_THR, EXPECTED_STUDENTS, IMGSZ, ROOT
from src.core.pipeline import HeadUpPipeline
from src.core.runner import process_image, run_stream
from src.core.stats import HeadUpStats
from src.utils.cv_io import imwrite, patch_cv2

patch_cv2()   # 工程路径含中文，必须在导入 ultralytics 之前打补丁

app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))

WEB_DIR = ROOT / "outputs" / "web"
UPLOAD_DIR = WEB_DIR / "uploads"
RESULT_DIR = WEB_DIR / "results"
for d in (UPLOAD_DIR, RESULT_DIR):
    d.mkdir(parents=True, exist_ok=True)

ALLOWED_IMG = {".jpg", ".jpeg", ".png", ".bmp"}
ALLOWED_VIDEO = {".mp4", ".avi", ".mov", ".mkv"}

# --------------------------------------------------------------------------
# 模型懒加载（首次请求时加载，避免启动就占显存）
# --------------------------------------------------------------------------
_pipelines: dict[str, HeadUpPipeline] = {}
_lock = threading.Lock()


def get_pipeline(mode: str, conf: float, imgsz: int) -> HeadUpPipeline:
    """按 (mode, conf, imgsz) 缓存管线实例。"""
    key = f"{mode}|{conf}|{imgsz}"
    with _lock:
        if key not in _pipelines:
            _pipelines[key] = HeadUpPipeline(mode=mode, conf=conf, imgsz=imgsz)
        return _pipelines[key]


def _save_upload(file_storage, allowed: set[str]) -> Path:
    """保存上传文件，返回本地路径。"""
    ext = Path(file_storage.filename or "").suffix.lower()
    if ext not in allowed:
        raise ValueError(f"不支持的文件类型：{ext}")
    path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    file_storage.save(path)
    return path


def _float_arg(name: str, default: float) -> float:
    try:
        return float(request.form.get(name, default))
    except (TypeError, ValueError):
        return default


def _int_arg(name: str, default: int) -> int:
    try:
        return int(float(request.form.get(name, default)))
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------
# 页面
# --------------------------------------------------------------------------
@app.route("/")
def index() -> str:
    return render_template("index.html", defaults={"conf": CONF_THR, "imgsz": IMGSZ, "expected": EXPECTED_STUDENTS})


# --------------------------------------------------------------------------
# 图片检测
# --------------------------------------------------------------------------
@app.post("/api/image")
def api_image():
    if "file" not in request.files:
        return jsonify({"error": "没有上传文件"}), 400
    try:
        path = _save_upload(request.files["file"], ALLOWED_IMG)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    mode = request.form.get("mode", "yolo2")
    conf = _float_arg("conf", CONF_THR)
    imgsz = _int_arg("imgsz", IMGSZ)
    expected = _int_arg("expected", EXPECTED_STUDENTS)

    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "图片解码失败"}), 400

    try:
        pipeline = get_pipeline(mode, conf, imgsz)
        annotated, summary = process_image(img, pipeline, expected=expected)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 500

    out_name = f"{path.stem}_result.jpg"
    imwrite(RESULT_DIR / out_name, annotated)
    summary["image_url"] = f"/files/{out_name}"
    summary["mode"] = mode
    return jsonify(summary)


# --------------------------------------------------------------------------
# 视频检测
# --------------------------------------------------------------------------
@app.post("/api/video")
def api_video():
    if "file" not in request.files:
        return jsonify({"error": "没有上传文件"}), 400
    try:
        path = _save_upload(request.files["file"], ALLOWED_VIDEO)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    mode = request.form.get("mode", "yolo2")
    conf = _float_arg("conf", CONF_THR)
    imgsz = _int_arg("imgsz", IMGSZ)
    expected = _int_arg("expected", EXPECTED_STUDENTS)
    stride = max(1, _int_arg("stride", 1))

    out_name = f"{path.stem}_result.mp4"
    out_path = RESULT_DIR / out_name
    try:
        pipeline = get_pipeline(mode, conf, imgsz)
        summary = run_stream(
            source=str(path), pipeline=pipeline, out_video=out_path,
            track=True, expected=expected, frame_stride=stride,
        )
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 500

    history = summary.pop("history", [])
    # 抽稀后的逐帧序列，前端用来画曲线
    summary["series"] = [
        {"frame": f["frame"], "total": f["total"], "up": f["up"], "rate": round(f["head_up_rate"], 4)}
        for f in history[:: max(1, len(history) // 200 or 1)]
    ]
    summary["video_url"] = f"/files/{out_name}"
    summary["mode"] = mode
    return jsonify(summary)


# --------------------------------------------------------------------------
# 实时摄像头检测
# --------------------------------------------------------------------------
class CameraWorker:
    """后台线程：读摄像头 → 检测 → 统计 → 缓存最新帧。"""

    def __init__(self) -> None:
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.frame_bytes: bytes | None = None
        self.stats = HeadUpStats(expected=EXPECTED_STUDENTS)
        self.lock = threading.Lock()
        self.running = False
        self.error: str | None = None
        self.fps = 0.0

    def start(self, cam: str, mode: str, conf: float, imgsz: int, expected: int, stride: int) -> None:
        self.stop()
        self.stop_event.clear()
        self.stats = HeadUpStats(expected=expected)
        self.error = None
        self.running = True
        self.thread = threading.Thread(
            target=self._loop, args=(cam, mode, conf, imgsz, stride), daemon=True
        )
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=3)
        self.running = False

    def _loop(self, cam: str, mode: str, conf: float, imgsz: int, stride: int) -> None:
        source: str | int = int(cam) if str(cam).isdigit() else cam
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            self.error = f"无法打开摄像头：{cam}"
            self.running = False
            return
        try:
            pipeline = get_pipeline(mode, conf, imgsz)
        except Exception as e:                       # 权重缺失等
            self.error = str(e)
            self.running = False
            cap.release()
            return

        idx, t0 = 0, time.time()
        processed = 0
        while not self.stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                self.error = "摄像头读取中断"
                break
            if idx % stride == 0:
                result = pipeline.process(frame, track=True)
                self.stats.update(result.labels, result.track_ids, frame_index=idx)
                annotated = pipeline.annotate(frame, result, self.stats)
                ok_enc, buf = cv2.imencode(".jpg", annotated)
                if ok_enc:
                    with self.lock:
                        self.frame_bytes = buf.tobytes()
                processed += 1
                self.fps = round(processed / max(time.time() - t0, 1e-6), 2)
            idx += 1
        cap.release()
        self.running = False


camera = CameraWorker()


@app.get("/api/camera/start")
def camera_start():
    cam = request.args.get("cam", "0")
    mode = request.args.get("mode", "yolo2")
    conf = float(request.args.get("conf", CONF_THR))
    imgsz = int(request.args.get("imgsz", IMGSZ))
    expected = int(request.args.get("expected", EXPECTED_STUDENTS))
    stride = max(1, int(request.args.get("stride", 1)))
    camera.start(cam, mode, conf, imgsz, expected, stride)
    return jsonify({"status": "starting", "cam": cam, "mode": mode})


@app.get("/api/camera/stop")
def camera_stop():
    camera.stop()
    return jsonify({"status": "stopped"})


@app.get("/api/camera/stats")
def camera_stats():
    s = camera.stats.summary()
    s["running"] = camera.running
    s["error"] = camera.error
    s["fps"] = camera.fps
    return jsonify(s)


@app.get("/api/camera/stream")
def camera_stream():
    def generate():
        while camera.running:          # 摄像头停止后结束流，避免一直推送最后一帧
            with camera.lock:
                frame = camera.frame_bytes
            if frame is None:
                time.sleep(0.05)
                continue
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            time.sleep(0.03)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


# --------------------------------------------------------------------------
@app.get("/files/<path:filename>")
def files(filename: str):
    return send_from_directory(RESULT_DIR, filename)


def main() -> None:
    parser = argparse.ArgumentParser(description="课堂抬头率检测网页服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    print(f"访问地址：http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
