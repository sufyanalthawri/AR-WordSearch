"""T1 filters, thresholds, edges, morphology, noise and blur."""
import math
import os
import time
from collections import deque
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from .config import (
    E_NAMES, INP_NAMES, M_NAMES, T_NAMES, F_NAMES,
    FILTER_NONE, FILTER_GAUSSIAN, FILTER_MEDIAN, FILTER_BILATERAL,
)
from .utils import to_gray, warp_perspective, morphology

def compute_sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def add_motion_blur(img: np.ndarray, k: int = 9, angle_deg: float = 0.0) -> np.ndarray:
    k = max(3, int(k) | 1)
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    if abs(angle_deg) > 1e-3:
        M = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle_deg, 1.0)
        kernel = cv2.warpAffine(kernel, M, (k, k))
        s = float(kernel.sum())
        if s > 1e-6:
            kernel /= s
    return cv2.filter2D(img, -1, kernel)


def add_synthetic_shadow(img: np.ndarray, strength: float = 0.55) -> np.ndarray:
    """Applies a realistic uneven diagonal illumination gradient for T1/T4 evaluation."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 1.0 - strength * (0.6 * (xx / max(w, 1)) + 0.4 * (yy / max(h, 1)))
    if img.ndim == 3:
        grad = grad[:, :, None]
    return np.clip(img.astype(np.float32) * grad, 0, 255).astype(np.uint8)


def add_gaussian_noise(img: np.ndarray, sigma: float = 18.0, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def apply_filter(gray: np.ndarray, mode: int) -> np.ndarray:

    mode = max(0, min(len(F_NAMES) - 1, int(mode)))
    if mode == FILTER_NONE:
        return gray
    if mode == FILTER_GAUSSIAN:
        return cv2.GaussianBlur(gray, (5, 5), 0)
    if mode == FILTER_MEDIAN:
        return cv2.medianBlur(gray, 5)
    if mode == FILTER_BILATERAL:
        return cv2.bilateralFilter(gray, 7, 50, 50)
    return gray


NORM_MODE = os.environ.get("AR_NORM", "base").strip().lower()


def normalise_light(bgr: np.ndarray) -> np.ndarray:

    img = bgr.astype(np.float32)
    means = img.reshape(-1, 3).mean(axis=0) + 1e-3
    gain = float(means.mean()) / means
    balanced = np.clip(img * gain.reshape(1, 1, 3), 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(balanced, cv2.COLOR_BGR2GRAY)

    if NORM_MODE == "retinex":
        # Single-scale Retinex on the luma: log(luma) - log(blurred luma), rescaled to 8-bit.
        f = np.log1p(gray.astype(np.float32))
        blur = cv2.GaussianBlur(f, (0, 0), 15.0)
        r = f - blur
        lo, hi = float(r.min()), float(r.max())
        return np.clip((r - lo) * (255.0 / max(hi - lo, 1e-6)), 0, 255).astype(np.uint8)
    if NORM_MODE == "homo":
        # Homomorphic filtering: divide out the low-frequency illumination in the log domain.
        f = np.log1p(gray.astype(np.float32))
        blur = cv2.GaussianBlur(f, (0, 0), 30.0)
        r = f - 0.9 * blur
        lo, hi = float(r.min()), float(r.max())
        return np.clip((r - lo) * (255.0 / max(hi - lo, 1e-6)), 0, 255).astype(np.uint8)
    if NORM_MODE.startswith("clahe"):
        # Clip limit is the only variable: the tile grid stays 8x8.
        limit = float(NORM_MODE[5:] or 2.0)
        return cv2.createCLAHE(clipLimit=limit, tileGridSize=(8, 8)).apply(gray)
    if NORM_MODE == "pct":
        lo, hi = np.percentile(gray, (2, 98))
        if hi - lo < 1e-6:
            return gray
        return np.clip((gray.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def apply_threshold(gray: np.ndarray, mode: int) -> np.ndarray:
    """Select Otsu or adaptive Gaussian thresholding."""
    mode = max(0, min(len(T_NAMES) - 1, int(mode)))
    if mode == 0:
        _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return b
    if mode == 1:
        block = max(19, (min(gray.shape[:2]) // 13) | 1)
        # Dynamic C offset scaled softly to local contrast so low-contrast scenes still segment
        c_val = int(np.clip(float(gray.std()) * 0.18, 5, 13))
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, c_val
        )
    raise ValueError(f"Unknown threshold mode: {mode}")


def apply_edges(gray: np.ndarray, mode: int) -> np.ndarray:
    mode = max(0, min(len(E_NAMES) - 1, int(mode)))
    if mode == 0:
        return gray
    if mode == 1:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.addWeighted(cv2.convertScaleAbs(gx), 0.5, cv2.convertScaleAbs(gy), 0.5, 0)
    med = float(np.median(gray))
    lo = int(max(20, 0.55 * med))
    hi = int(min(220, max(lo + 40, 1.35 * med)))
    return cv2.Canny(gray, lo, hi)


def apply_morph(binary: np.ndarray, mode: int, k: int) -> np.ndarray:
    mode = max(0, min(len(M_NAMES) - 1, int(mode)))
    if mode == 0 or k < 2:
        return binary
    k = max(2, int(k) | 1)
    kernel = np.ones((k, k), np.uint8)
    if mode == 1:
        return morphology(binary, 'erode', kernel)
    if mode == 2:
        return morphology(binary, 'dilate', kernel)
    if mode == 3:
        return morphology(binary, 'open', kernel)
    if mode == 4:
        return morphology(binary, 'close', kernel)
    skel = np.zeros(binary.shape, np.uint8)
    img = binary.copy()
    for _ in range(40):
        er = morphology(img, 'erode', kernel)
        tmp = cv2.subtract(img, morphology(er, 'dilate', kernel))
        skel = cv2.bitwise_or(skel, tmp)
        img = er
        if cv2.countNonZero(img) == 0:
            break
    return skel


def apply_inpainting(gray: np.ndarray, mask: Optional[np.ndarray], mode: int) -> np.ndarray:
    if mode == 0 or mask is None or np.max(mask) == 0:
        return gray
    flag = cv2.INPAINT_TELEA if mode == 1 else cv2.INPAINT_NS
    return cv2.inpaint(gray, (mask > 0).astype(np.uint8) * 255, 3, flag)


def make_binary(gsmall: np.ndarray, cfg: tuple) -> Tuple[np.ndarray, np.ndarray]:
    f, t, e, m, k, d = cfg
    filtered = apply_filter(gsmall, f)
    b = apply_threshold(filtered, t)
    if e > 0:
        b = apply_morph(apply_edges(filtered, e), 4, 3)
    return apply_morph(b, m, k), filtered


class ImageEnhancer:
    """
    Dynamic Classical Image Enhancement Layer:
    - Solves Color Casts (warm/cool lighting, colored paper) via bounded Gray-World White Balance
      and CIE-LAB L-channel luminance extraction.
    - Solves Uneven Lighting & Shadows via Auto-Gamma + Illumination Normalization (division
      by smooth background estimate) + dynamic CLAHE.
    - Solves Distant/Soft Capture via adaptive Unsharp Masking.
    """

    def __init__(self, mode: int = 1):
        # 0 = Off, 1 = Auto (adaptive to scene statistics), 2 = Strong
        self.mode = mode
        self._clahe_soft = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._clahe_strong = cv2.createCLAHE(clipLimit=3.2, tileGridSize=(8, 8))

    @staticmethod
    def white_balance(bgr: np.ndarray, strength: float = 0.65) -> np.ndarray:
        """Bounded Gray-World White Balance to remove color casts without boosting dark noise."""
        if bgr is None or bgr.ndim != 3:
            return bgr
        b, g, r = cv2.split(bgr.astype(np.float32))
        mb, mg, mr = float(b.mean()), float(g.mean()), float(r.mean())
        avg = (mb + mg + mr) / 3.0
        if avg < 10.0:
            return bgr
        kb = np.clip(avg / max(mb, 1.0), 0.72, 1.38)
        kg = np.clip(avg / max(mg, 1.0), 0.72, 1.38)
        kr = np.clip(avg / max(mr, 1.0), 0.72, 1.38)
        kb = 1.0 + strength * (kb - 1.0)
        kg = 1.0 + strength * (kg - 1.0)
        kr = 1.0 + strength * (kr - 1.0)
        out = cv2.merge([
            np.clip(b * kb, 0, 255),
            np.clip(g * kg, 0, 255),
            np.clip(r * kr, 0, 255),
        ])
        return out.astype(np.uint8)

    @staticmethod
    def auto_gamma(gray: np.ndarray) -> np.ndarray:
        """Automatically lifts dark scenes and tames overexposed frames using a fast LUT."""
        med = float(np.median(gray[::4, ::4]))
        if med >= 95.0:
            return gray
        target = 135.0
        gamma = math.log(target / 255.0) / math.log(np.clip(med, 12.0, 254.0) / 255.0)
        gamma = float(np.clip(gamma, 0.55, 1.85))
        inv_g = 1.0 / gamma
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** inv_g) * 255.0, 0, 255).astype(np.uint8)
        return cv2.LUT(gray, lut)

    @staticmethod
    def normalize_illumination(gray: np.ndarray, kernel_frac: float = 0.14) -> np.ndarray:
        """
        Eliminates cast shadows & lighting gradients by dividing by a smooth local background
        estimate (morphological closing + Gaussian blur). Ideal for warped paper canvases.
        """
        h, w = gray.shape[:2]
        shrink = max(1, min(h, w) // 220)
        shape = (max(1, w // shrink), max(1, h // shrink))
        coarse = cv2.resize(gray, shape, interpolation=cv2.INTER_AREA) if shrink > 1 else gray
        k = max(7, int(min(coarse.shape) * kernel_frac) | 1)
        k = min(k, 41)
        dia = max(5, (k // 2) | 1)
        upper = morphology(coarse, 'dilate', cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dia, dia)))
        bg = cv2.GaussianBlur(upper, (k, k), 0)
        if shrink > 1:
            bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
        bg = np.maximum(bg, 25).astype(np.float32)
        return cv2.divide(gray.astype(np.float32), bg, scale=245, dtype=cv2.CV_8U)

    @staticmethod
    def unsharp_mask(gray: np.ndarray, amount: float = 0.55) -> np.ndarray:
        blur = cv2.GaussianBlur(gray, (0, 0), 1.4)
        return cv2.addWeighted(gray, 1.0 + amount, blur, -amount, 0)

    def enhance_frame_for_detection(self, bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepares a camera/video frame for grid detection:
        Returns (wb_bgr, enhanced_gray) while preserving paper-vs-background boundary contrast.
        """
        if self.mode == 0:
            return bgr, to_gray(bgr)

        wb = self.white_balance(bgr, strength=0.60 if self.mode == 1 else 0.85)
        # LAB L-channel is resilient against colored lights & colored paper
        lab = cv2.cvtColor(wb, cv2.COLOR_BGR2LAB)
        gray = lab[:, :, 0]

        # Dynamic assessment of lighting & contrast
        p10, p50, p90 = np.percentile(gray[::4, ::4], [10, 50, 90])
        contrast = float(p90 - p10)

        if p50 < 90.0:
            gray = self.auto_gamma(gray)

        if self.mode == 2 or 10.0 < contrast < 70.0:
            gray = self._clahe_strong.apply(gray) if self.mode == 2 else self._clahe_soft.apply(gray)
        return wb, gray

    def enhance_warped_canvas(self, warped_bgr: np.ndarray, cell_px: float) -> np.ndarray:
        """
        Prepares the warped grid canvas for high-accuracy letter reading:
        Applies full shadow/illumination normalization + contrast stretch + adaptive sharpening.
        """
        if self.mode == 0:
            return to_gray(warped_bgr)

        wb = self.white_balance(warped_bgr, strength=0.70)
        gray = cv2.cvtColor(wb, cv2.COLOR_BGR2LAB)[:, :, 0]
        # Inside the warped grid, everything is paper + ink -> full illumination division erases shadows
        norm = self.normalize_illumination(gray, kernel_frac=0.16)
        if self.mode == 2 or float(norm.std()) < 40.0:
            norm = self._clahe_soft.apply(norm)
        # Gently sharpen distant / small-cell captures
        sharp = compute_sharpness(norm)
        if sharp > 40.0 and (cell_px < 42.0 or sharp < 350.0):
            norm = self.unsharp_mask(norm, amount=0.55 if self.mode == 1 else 0.80)
        return norm


class StageTimer:
    """Tracks per-stage execution times (ms) and rolling Median FPS."""

    def __init__(self, maxlen: int = 60):
        self.frame_times = deque(maxlen=maxlen)
        self.stages: Dict[str, deque] = {}
        self._t0 = time.perf_counter()

    def mark_frame(self):
        now = time.perf_counter()
        dt = now - self._t0
        self._t0 = now
        if dt > 1e-6:
            self.frame_times.append(dt)

    def record(self, name: str, dt_sec: float):
        if name not in self.stages:
            self.stages[name] = deque(maxlen=30)
        self.stages[name].append(dt_sec * 1000.0)

    def median_fps(self) -> float:
        if not self.frame_times:
            return 0.0
        med_dt = float(np.median(self.frame_times))
        return 1.0 / med_dt if med_dt > 1e-6 else 0.0

    def stage_ms(self, name: str) -> float:
        q = self.stages.get(name)
        return float(np.median(q)) if q else 0.0

    def summary_str(self) -> str:
        order = ("prep", "track", "read", "search", "render")
        return " | ".join(f"{k}:{self.stage_ms(k):.1f}ms" for k in order if k in self.stages)
