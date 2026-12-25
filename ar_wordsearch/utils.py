
import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import ARABIC_28, ENGLISH_26, AUTO_WORDS_AR, AUTO_WORDS_EN
from .b1_arabic import normalize_arabic_text

try:  # T6 is an optional module; the wrappers below fall back to OpenCV without it.
    from . import t6_numpy as _t6
except ImportError:  # pragma: no cover
    _t6 = None

T6_ENABLED = False


GREY_MODE = os.environ.get("AR_GREY", "weighted").strip().lower()


def to_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    if GREY_MODE == "max":
        return np.max(frame, axis=2).astype(np.uint8)
    if GREY_MODE == "lab_l":
        return cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[:, :, 0]
    if GREY_MODE == "pct":
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lo, hi = np.percentile(g, (2, 98))
        if hi - lo < 1e-6:
            return g
        return np.clip((g.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def downscale(frame: np.ndarray, max_side: int = 640) -> Tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    if max(h, w) <= max_side:
        return frame, 1.0
    s = max_side / float(max(h, w))
    return cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s


def compute_psnr(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse < 1e-6:
        return 99.0
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


def read_image(path) -> Optional[np.ndarray]:
    data = np.fromfile(os.fspath(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def write_image(path, image: np.ndarray):
    ok, data = cv2.imencode(Path(path).suffix, image)
    if not ok:
        raise OSError(f"Cannot encode image: {path}")
    data.tofile(os.fspath(path))


# ============================== T6 routing ==============================
def t6_available() -> bool:
    return _t6 is not None


def set_t6(enabled: bool) -> None:
    """Route the T6 primitives through t6_numpy (True) or OpenCV (False)."""
    global T6_ENABLED
    if enabled and _t6 is None:
        raise RuntimeError("--t6 requested but ar_wordsearch/t6_numpy.py could not be imported")
    T6_ENABLED = bool(enabled)


def backend_name() -> str:
    return "numpy-t6" if (T6_ENABLED and _t6 is not None) else "opencv"


def get_perspective_transform(src, dst) -> np.ndarray:
    """4-point homography: cv2.getPerspectiveTransform or normalised DLT."""
    if T6_ENABLED and _t6 is not None:
        return _t6.dlt_homography(np.asarray(src, np.float64).reshape(4, 2),
                                  np.asarray(dst, np.float64).reshape(4, 2))
    return cv2.getPerspectiveTransform(np.float32(src).reshape(4, 2), np.float32(dst).reshape(4, 2))


def find_homography(src, dst, ransac_thresh: float = 3.0, max_iters: int = 2000):
    """RANSAC homography: cv2.findHomography or DLT+RANSAC in t6_numpy."""
    if T6_ENABLED and _t6 is not None:
        return _t6.ransac_homography(np.asarray(src, np.float64).reshape(-1, 2),
                                     np.asarray(dst, np.float64).reshape(-1, 2),
                                     thresh=ransac_thresh, max_iters=max_iters)
    return cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, ransac_thresh)


def warp_perspective(img: np.ndarray, H: np.ndarray, dsize, flags: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Perspective warp: cv2.warpPerspective or inverse bilinear warp in t6_numpy."""
    if T6_ENABLED and _t6 is not None:
        interp = "nearest" if flags == cv2.INTER_NEAREST else "linear"
        return _t6.warp_perspective(img, H, dsize, interp=interp)
    return cv2.warpPerspective(img, H, dsize, flags=flags)


def morphology(img: np.ndarray, op: str, kernel=None) -> np.ndarray:
    """Erode/dilate/open/close: cv2 morphology or t6_numpy."""
    if T6_ENABLED and _t6 is not None:
        return _t6.morphology(img, op, kernel)
    k = np.ones((3, 3), np.uint8) if kernel is None else kernel
    name = str(op).lower()
    if name == "erode":
        return cv2.erode(img, k, iterations=1)
    if name == "dilate":
        return cv2.dilate(img, k, iterations=1)
    if name == "open":
        return cv2.morphologyEx(img, cv2.MORPH_OPEN, k)
    if name == "close":
        return cv2.morphologyEx(img, cv2.MORPH_CLOSE, k)
    raise ValueError(f"Unknown morphology op: {op}")


def connected_components(binary: np.ndarray, connectivity: int = 8):
    """Label components with OpenCV's (n, labels, stats, centroids) layout."""
    if T6_ENABLED and _t6 is not None:
        return _t6.connected_components(binary, connectivity)
    return cv2.connectedComponentsWithStats(binary, connectivity=connectivity)


def ncc_scores(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Glyph/template matching scores (NCC == dot product of normalised vectors)."""
    if T6_ENABLED and _t6 is not None:
        return _t6.ncc_scores(A, B).astype(np.float32)
    return np.asarray(A, np.float32) @ np.asarray(B, np.float32).T


# ============================== Word Lists ==============================

def validate_words(words: List[str], arabic: bool) -> List[str]:
    words = [normalize_arabic_text(w) if arabic else w.upper() for w in words]
    alphabet = set(ARABIC_28 if arabic else ENGLISH_26)
    if not 1 <= len(words) <= 40 or any(not w or any(c not in alphabet for c in w) for w in words):
        lang = "Arabic" if arabic else "English A-Z"
        raise ValueError(f"Expected 1 to 40 words in {lang}. Use --arabic for Arabic; word files must be UTF-8.")
    if len(set(words)) != len(words):
        raise ValueError("The word list has duplicates after normalization. Use distinct words.")
    return words


def load_words(path: str, arabic: bool = False, auto: bool = False) -> List[str]:
    if auto:
        return validate_words(AUTO_WORDS_AR if arabic else AUTO_WORDS_EN, arabic)
    with open(path, encoding="utf-8-sig") as f:
        words = [w.strip() for w in f if w.strip()]
    return validate_words(words, arabic)
