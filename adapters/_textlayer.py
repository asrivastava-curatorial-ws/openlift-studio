"""Text layers for videos: lines of words in Latin and Indian scripts (bundled Noto fonts, HarfBuzz shaping
through Pillow's raqm layout), wrapped to a width, drawn once as RGBA and then blended onto frames.

Each word gets the font of its script, so a Hindi line with an English word renders both correctly.
Needs Pillow and numpy.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
SCRIPTS = [  # (first, last code point, font file)
    (0x0900, 0x097F, "NotoSansDevanagari-Bold.ttf"),
    (0x0980, 0x09FF, "NotoSansBengali-Bold.ttf"),
    (0x0A00, 0x0A7F, "NotoSansGurmukhi-Bold.ttf"),
    (0x0A80, 0x0AFF, "NotoSansGujarati-Bold.ttf"),
    (0x0B00, 0x0B7F, "NotoSansOriya-Bold.ttf"),
    (0x0B80, 0x0BFF, "NotoSansTamil-Bold.ttf"),
    (0x0C00, 0x0C7F, "NotoSansTelugu-Bold.ttf"),
    (0x0C80, 0x0CFF, "NotoSansKannada-Bold.ttf"),
    (0x0D00, 0x0D7F, "NotoSansMalayalam-Bold.ttf"),
    (0xA8E0, 0xA8FF, "NotoSansDevanagari-Bold.ttf"),
]
LATIN = "NotoSans-Bold.ttf"


def font_file(word: str) -> str:
    for ch in word:
        cp = ord(ch)
        for a, b, f in SCRIPTS:
            if a <= cp <= b:
                return f
    return LATIN


@lru_cache(maxsize=64)
def font(file: str, px: int) -> ImageFont.FreeTypeFont:
    path = FONT_DIR / file
    try:
        return ImageFont.truetype(str(path), px, layout_engine=ImageFont.Layout.RAQM)
    except (OSError, KeyError, ValueError):  # no raqm in this Pillow build: basic layout still draws Latin
        return ImageFont.truetype(str(path), px)


def hex_rgb(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


class Layer:
    """An RGBA picture of a line, with the box of each word (x0, y0, x1, y1) for karaoke sweeps."""

    def __init__(self, rgba: np.ndarray, boxes: list[tuple[int, int, int, int]]):
        self.rgba = rgba
        self.boxes = boxes

    @property
    def w(self) -> int:
        return self.rgba.shape[1]

    @property
    def h(self) -> int:
        return self.rgba.shape[0]


def layout(text: str, px: int, max_width: int) -> tuple[list[list[tuple[str, str, float]]], int, int, int]:
    """Wrap words greedily. Returns (rows of (word, font file, width)), row height, ascent, space width."""
    words = text.split()
    asc = max((font(font_file(w), px).getmetrics()[0] for w in words), default=px)
    desc = max((font(font_file(w), px).getmetrics()[1] for w in words), default=px // 4)
    space = int(font(LATIN, px).getlength(" "))
    rows: list[list[tuple[str, str, float]]] = [[]]
    width = 0.0
    for w in words:
        ff = font_file(w)
        wl = font(ff, px).getlength(w)
        if rows[-1] and width + space + wl > max_width:
            rows.append([])
            width = 0.0
        rows[-1].append((w, ff, wl))
        width += (space if len(rows[-1]) > 1 else 0) + wl
    return rows, asc + desc, asc, space


def render(text: str, px: int, fill: str, max_width: int, stroke: str | None = "#000000", stroke_alpha: int = 160,
           align: str = "center", line_gap: float = 0.12) -> Layer:
    """Draw `text` (wrapped to max_width) as an RGBA layer; stroke draws a soft dark outline for legibility."""
    rows, row_h, asc, space = layout(text, px, max_width)
    sw = max(1, px // 16) if stroke else 0
    gap = int(row_h * line_gap)
    widths = [sum(w for _, _, w in r) + space * max(0, len(r) - 1) for r in rows]
    W = int(max(widths, default=1)) + 2 * sw + 2
    H = len(rows) * row_h + (len(rows) - 1) * gap + 2 * sw + 2
    fill_mask = Image.new("L", (W, H), 0)
    stroke_mask = Image.new("L", (W, H), 0)
    df, ds = ImageDraw.Draw(fill_mask), ImageDraw.Draw(stroke_mask)
    boxes = []
    for ri, row in enumerate(rows):
        x = sw + 1 + {"center": (W - 2 * sw - 2 - widths[ri]) / 2, "left": 0, "right": W - 2 * sw - 2 - widths[ri]}[align]
        base = sw + 1 + ri * (row_h + gap) + asc
        for w, ff, wl in row:
            f = font(ff, px)
            if sw:
                ds.text((x, base), w, font=f, fill=255, anchor="ls", stroke_width=sw, stroke_fill=255)
            df.text((x, base), w, font=f, fill=255, anchor="ls")
            boxes.append((int(x - sw), int(base - asc - sw), int(x + wl + sw + 1), int(base - asc + row_h + sw)))
            x += wl + space
    rgba = np.zeros((H, W, 4), np.uint8)
    fm = np.asarray(fill_mask, np.uint16)
    sm = np.asarray(stroke_mask, np.uint16) * stroke_alpha // 255 if sw else np.zeros_like(fm)
    fr, fg, fb = hex_rgb(fill)
    sr, sg, sb = hex_rgb(stroke or "#000000")
    a = np.maximum(fm, sm)
    # colour = fill where the glyph is, stroke colour in the outline around it
    with np.errstate(divide="ignore", invalid="ignore"):
        wf = np.where(a > 0, fm * 255 // np.maximum(a, 1), 0)
    for i, (cf, cs) in enumerate(((fr, sr), (fg, sg), (fb, sb))):
        rgba[..., i] = (cf * wf + cs * (255 - wf)) // 255
    rgba[..., 3] = a.clip(0, 255)
    return Layer(rgba, boxes)


def blend(frame: np.ndarray, rgba: np.ndarray, x: int, y: int, alpha: float = 1.0,
          clip: tuple[int, int] | None = None) -> None:
    """Alpha-blend rgba onto frame (uint8 RGB) at (x, y), in place. clip=(x0, x1) limits the columns of the
    layer that are drawn (for karaoke sweeps)."""
    H, W = frame.shape[:2]
    h, w = rgba.shape[:2]
    lx0, lx1 = (0, w) if clip is None else (max(0, clip[0]), min(w, clip[1]))
    fx0, fy0 = x + lx0, y
    fx1, fy1 = x + lx1, y + h
    if fx0 >= W or fy0 >= H or fx1 <= 0 or fy1 <= 0 or lx1 <= lx0 or alpha <= 0:
        return
    ox0, oy0 = max(0, -fx0), max(0, -fy0)
    fx0, fy0, fx1, fy1 = max(0, fx0), max(0, fy0), min(W, fx1), min(H, fy1)
    src = rgba[oy0: oy0 + (fy1 - fy0), lx0 + ox0: lx0 + ox0 + (fx1 - fx0)]
    a = src[..., 3:4].astype(np.uint16)
    if alpha < 1:
        a = (a * int(alpha * 255)) // 255
    dst = frame[fy0:fy1, fx0:fx1]
    dst[:] = ((src[..., :3].astype(np.uint16) * a + dst.astype(np.uint16) * (255 - a) + 127) // 255).astype(np.uint8)


def box(frame: np.ndarray, x0: int, y0: int, x1: int, y1: int, rgb: tuple[int, int, int], alpha: float) -> None:
    """A translucent filled rectangle (caption backgrounds, bars)."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return
    a = int(alpha * 255)
    dst = frame[y0:y1, x0:x1]
    col = np.array(rgb, np.uint16) * a
    dst[:] = ((col + dst.astype(np.uint16) * (255 - a) + 127) // 255).astype(np.uint8)
