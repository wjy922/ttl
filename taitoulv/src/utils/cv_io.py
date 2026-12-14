# -*- coding: utf-8 -*-
"""OpenCV 中文路径兼容封装。

Windows 下 cv2.imread / cv2.imwrite 不支持非 ASCII 路径（本工程路径含中文），
这里统一改为 np.fromfile + cv2.imdecode / cv2.imencode + tofile，
并提供 patch_cv2() 把 cv2 的两个函数整体替换掉，
这样 ultralytics 内部直接调用 cv2.imread 时也能正常工作。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """读取图片（支持中文路径），失败返回 None。"""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, flags)
    except Exception:
        return None


def imwrite(path: str | Path, img: np.ndarray, params: list[int] | None = None) -> bool:
    """写出图片（支持中文路径），成功返回 True。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".jpg"
    ok, buf = cv2.imencode(ext, img, params or [])
    if not ok:
        return False
    buf.tofile(str(path))
    return True


_PATCHED = False


def patch_cv2() -> None:
    """把 cv2.imread / cv2.imwrite 替换为中文路径兼容版本（幂等）。"""
    global _PATCHED
    if _PATCHED:
        return
    cv2.imread = imread                                   # type: ignore[assignment]
    cv2.imwrite = imwrite                                 # type: ignore[assignment]
    _PATCHED = True
