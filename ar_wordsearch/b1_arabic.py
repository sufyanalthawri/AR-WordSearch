
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import FONT_FILES_AR, ARABIC_28, ARABIC_FAMILIES

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:  # pragma: no cover
    HAS_PIL = False

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    HAS_ARABIC = HAS_PIL
except ImportError:  # pragma: no cover
    HAS_ARABIC = False


def normalize_arabic_text(text: str) -> str:
    rep = {
        "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
        "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي", "ـ": "",
    }
    out = []
    for ch in text.strip():
        if "\u064b" <= ch <= "\u065f":
            continue
        out.append(rep.get(ch, ch))
    return "".join(out)


def _find_font(candidates: List[str], size: int):
    if not HAS_PIL:
        return None
    search_dirs = [
        "",
        "/usr/share/fonts/truetype/dejavu/",
        "/usr/share/fonts/truetype/liberation/",
        "/usr/share/fonts/truetype/liberation2/",
        "/usr/share/fonts/truetype/noto/",
        "/usr/share/fonts/truetype/freefont/",
        os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts"),
        "/Library/Fonts/",
        "/System/Library/Fonts/Supplemental/",
    ]
    for name in candidates:
        for d in search_dirs:
            full = os.path.join(d, name) if d else name
            if os.path.isfile(full):
                try:
                    return ImageFont.truetype(full, size, layout_engine=ImageFont.Layout.BASIC)
                except Exception:
                    continue
        try:
            return ImageFont.truetype(name, size, layout_engine=ImageFont.Layout.BASIC)
        except Exception:
            continue
    return None


def _has_arabic_glyphs(font) -> bool:
    if font is None:
        return False
    # Missing characters all return the same .notdef drawing. Reject tofu fonts.
    missing = bytes(font.getmask("\U0010ffff"))
    masks = [bytes(font.getmask(ch)) for ch in ARABIC_28]
    return all(m and any(m) and m != missing for m in masks) and len(set(masks)) >= 25


_FONT_CACHE: Dict[Tuple[str, int], object] = {}

AR_FONT_PREFERENCE = [
    "NotoNaskhArabic-Regular.ttf", "NotoNaskhArabic-Bold.ttf",
    "NotoSansArabic-Regular.ttf", "NotoKufiArabic-Regular.ttf",
] + FONT_FILES_AR


def get_arabic_font(size: int):
    key = ("ar", size)
    if key not in _FONT_CACHE:
        if not HAS_ARABIC:
            raise ValueError("Arabic mode needs Pillow, arabic-reshaper and python-bidi. "
                             "Install them with: python -m pip install -r requirements.txt")
        override = os.environ.get("AR_WORDSEARCH_FONT")
        tried: List[str] = []
        font = None
        for name in ([override] if override else []) + AR_FONT_PREFERENCE:
            if not name:
                continue
            tried.append(name)
            candidate = _find_font([name], size)
            if candidate is not None and _has_arabic_glyphs(candidate):
                font = candidate
                break
        if font is None:
            raise ValueError(
                "Arabic mode found no installed font with Arabic glyphs. Looked for: "
                + ", ".join(tried[:6]) + (" ..." if len(tried) > 6 else "")
                + ". Install Noto Naskh Arabic (or any Arabic TrueType face), or set "
                  "AR_WORDSEARCH_FONT to the full path of a .ttf that has Arabic glyphs.")
        _FONT_CACHE[key] = font
    return _FONT_CACHE[key]


def draw_arabic_centered(draw, text: str, cx: float, cy: float, font, color=(15, 15, 15)):
    if not HAS_ARABIC or font is None:
        return
    bidi = get_display(arabic_reshaper.reshape(text))
    bbox = draw.textbbox((0, 0), bidi, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((cx - tw / 2.0 - bbox[0], cy - th / 2.0 - bbox[1]), bidi, font=font, fill=color)


def put_arabic(img: np.ndarray, text: str, x: int, y: int, font_size: int = 20, color=(255, 255, 255)) -> np.ndarray:
    try:
        if not HAS_ARABIC:
            raise RuntimeError("no arabic libs")
        font = get_arabic_font(font_size)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        bidi = get_display(arabic_reshaper.reshape(text))
        draw.text((x, y), bidi, font=font, fill=(int(color[2]), int(color[1]), int(color[0])))
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    except Exception:
        cv2.putText(img, "AR", (int(x), int(y + font_size)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return img


def arabic_text_width(text: str, font_size: int = 20) -> int:
    try:
        if not HAS_ARABIC:
            return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0]
        font = get_arabic_font(font_size)
        bidi = get_display(arabic_reshaper.reshape(text))
        bbox = font.getbbox(bidi)
        return int(bbox[2] - bbox[0] + 10)
    except Exception:
        return 60
