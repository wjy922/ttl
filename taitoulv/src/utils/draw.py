# -*- coding: utf-8 -*-
"""绘制工具：支持中文文字（cv2.putText 只支持 ASCII，中文需用 PIL 渲染）。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Windows 常见中文字体，按优先级回退
_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",      # 微软雅黑
    r"C:\Windows\Fonts\simhei.ttf",    # 黑体
    r"C:\Windows\Fonts\simsun.ttc",    # 宋体
    r"C:\Windows\Fonts\arial.ttf",
]


@lru_cache(maxsize=16)
def get_font(size: int = 20) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """按字号获取中文字体，找不到时退回 PIL 默认字体。"""
    for path in _FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_text(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    color: tuple[int, int, int] = (255, 255, 255),
    size: int = 20,
    bg: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """在 BGR 图上绘制（可带背景底的）中文文字，org 为文字左上角。"""
    if not text:
        return img
    h, w = img.shape[:2]
    font = get_font(size)

    # 先在透明层上量文字尺寸
    dummy = Image.new("RGB", (1, 1))
    d = ImageDraw.Draw(dummy)
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=font)
    tw, th = x1 - x0, y1 - y0

    x, y = int(org[0]), int(org[1])
    x = max(0, min(x, w - tw - 1))
    y = max(0, min(y, h - th - 1))

    if bg is not None:
        cv2.rectangle(img, (x - 2, y - 2), (x + tw + 2, y + th + 4), bg, -1)

    # 只裁出文字区域做 PIL 渲染，避免整图转换开销
    x_end, y_end = min(w, x + tw + 4), min(h, y + th + 6)
    if x_end <= x or y_end <= y:
        return img
    roi = img[y:y_end, x:x_end]
    pil_roi = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil_roi).text((0, 0), text, font=font, fill=(color[2], color[1], color[0]))
    img[y:y_end, x:x_end] = cv2.cvtColor(np.array(pil_roi), cv2.COLOR_RGB2BGR)
    return img


def draw_panel(img: np.ndarray, lines: list[str], org: tuple[int, int] = (10, 10),
               size: int = 22, line_gap: int = 8) -> np.ndarray:
    """左上角绘制半透明信息面板。"""
    if not lines:
        return img
    font = get_font(size)
    dummy = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    widths, heights = [], []
    for line in lines:
        x0, y0, x1, y1 = dummy.textbbox((0, 0), line, font=font)
        widths.append(x1 - x0)
        heights.append(y1 - y0)
    panel_w = max(widths) + 20
    panel_h = sum(heights) + line_gap * (len(lines) - 1) + 20

    x, y = org
    overlay = img[y : y + panel_h, x : x + panel_w]
    if overlay.size:
        dark = np.zeros_like(overlay)
        cv2.addWeighted(overlay, 0.35, dark, 0.65, 0, overlay)

    cur_y = y + 8
    for line, th in zip(lines, heights):
        draw_text(img, line, (x + 10, cur_y), color=(255, 255, 255), size=size)
        cur_y += th + line_gap
    return img
