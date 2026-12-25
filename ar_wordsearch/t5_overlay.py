
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import PALETTE
from .utils import warp_perspective
from .b1_arabic import put_arabic, arabic_text_width, get_arabic_font, draw_arabic_centered, HAS_ARABIC
from .t2_grid import Grid
from .t3_reading import Hit


class Overlay:
    def __init__(self, g: Grid, word_colors: Dict[str, Tuple[int, int, int]]):
        self.g = g
        self.word_colors = word_colors
        self.base_canvas: Optional[np.ndarray] = None
        self.base_key = None

    def build(self, hits: List[Hit], occl_pixels: Optional[np.ndarray], alt: int = 0) -> np.ndarray:
        g = self.g
        key = (tuple((h.word, tuple(h.cells), h.doubtful, h.bent) for h in hits), alt)
        if key != self.base_key or self.base_canvas is None:
            canvas = np.zeros((g.size[1], g.size[0], 4), np.uint8)
            per_word: Dict[str, List[Hit]] = {}
            for hit in hits:
                per_word.setdefault(hit.word, []).append(hit)

            for word, hs in per_word.items():
                draw_hits = [hs[alt % len(hs)]] if hs[0].bent else hs
                for hit in draw_hits:
                    color = self.word_colors.get(word, PALETTE[0])
                    alpha = 90 if hit.doubtful else 145
                    pts_f = np.float32([[(c + 0.5) * g.cell, (r + 0.5) * g.cell] for r, c in hit.cells])
                    if not len(pts_f):
                        continue
                    if len(pts_f) > 1:
                        # A highlight covers whole cells: run the stroke out to the outer edge of
                        # the first and last cell instead of stopping at their centres, so an
                        # N-letter word reads as N cells rather than N-1.
                        half = g.cell * 0.5
                        for i, j in ((0, 1), (-1, -2)):
                            d = pts_f[i] - pts_f[j]
                            n = float(np.hypot(d[0], d[1]))
                            if n > 1e-3:
                                pts_f[i] = pts_f[i] + d / n * half
                    pts = np.int32(pts_f)

                    m = np.zeros((g.size[1], g.size[0]), np.uint8)
                    thick = max(4, g.cell // 5) if hit.doubtful else max(8, int(g.cell * 0.42))

                    if hit.doubtful:
                        for a, b in zip(pts[:-1], pts[1:]):
                            dist = float(np.linalg.norm(b - a))
                            steps = max(4, int(dist / 10))
                            for k in range(0, steps, 2):
                                p1 = tuple(np.int32(a + (b - a) * (k / steps)))
                                p2 = tuple(np.int32(a + (b - a) * (min(k + 1, steps) / steps)))
                                cv2.line(m, p1, p2, 255, thick, cv2.LINE_AA)
                    elif len(pts) > 1:
                        cv2.polylines(m, [pts], False, 255, thick, cv2.LINE_AA)

                    rad = thick // 2
                    cv2.circle(m, tuple(pts[0]), rad, 255, -1, cv2.LINE_AA)
                    cv2.circle(m, tuple(pts[-1]), rad, 255, -1, cv2.LINE_AA)

                    sel = m > 0
                    prev_a = canvas[sel, 3:4].astype(np.float32) / 255.0
                    new_a = alpha / 255.0
                    out_a = new_a + prev_a * (1.0 - new_a)
                    col_vec = np.array(color, np.float32).reshape(1, 3)
                    blended = (col_vec * new_a + canvas[sel, :3].astype(np.float32) * prev_a * (1.0 - new_a)) / np.maximum(out_a, 1e-6)
                    canvas[sel, :3] = np.clip(blended, 0, 255).astype(np.uint8)
                    canvas[sel, 3:4] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)

                    if hit.bent and len(pts) > 1:
                        cv2.arrowedLine(canvas, tuple(pts[-2]), tuple(pts[-1]),
                                        (255, 255, 255, 235), max(2, g.cell // 22), cv2.LINE_AA, tipLength=0.35)
                        badge_r = max(9, g.cell // 5)
                        for idx_c, pt in enumerate(pts, start=1):
                            bx = int(pt[0] - g.cell * 0.28)
                            by = int(pt[1] - g.cell * 0.28)
                            cv2.circle(canvas, (bx, by), badge_r, (35, 35, 35, 235), -1, cv2.LINE_AA)
                            cv2.circle(canvas, (bx, by), badge_r, (255, 255, 255, 240), 1, cv2.LINE_AA)
                            txt = str(idx_c)
                            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                            cv2.putText(canvas, txt, (bx - tw // 2, by + th // 2),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255, 255), 1, cv2.LINE_AA)

            self.base_canvas, self.base_key = canvas, key

        out = self.base_canvas
        if occl_pixels is not None and occl_pixels.shape[:2] == out.shape[:2] and np.any(occl_pixels > 0):
            out = out.copy()
            out[occl_pixels > 0, 3] = 0
        return out


def project_overlay(frame: np.ndarray, canvas: np.ndarray,
                    H_canvas2frame: np.ndarray, fade: float = 1.0) -> np.ndarray:
    h, w = frame.shape[:2]
    ch, cw = canvas.shape[:2]
    corners = cv2.perspectiveTransform(np.float32([[[0, 0], [cw, 0], [cw, ch], [0, ch]]]), H_canvas2frame)[0]
    if not np.isfinite(corners).all():
        return frame
    x0, y0 = np.maximum(np.floor(corners.min(axis=0)).astype(int) - 2, [0, 0])
    x1, y1 = np.minimum(np.ceil(corners.max(axis=0)).astype(int) + 3, [w, h])
    if x1 <= x0 or y1 <= y0:
        return frame
    local = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64) @ H_canvas2frame
    projected = warp_perspective(canvas, local, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR)
    a = projected[:, :, 3:4].astype(np.float32) * (fade / 255.0)
    out = frame.copy()
    roi = frame[y0:y1, x0:x1]
    out[y0:y1, x0:x1] = np.clip(roi * (1.0 - a) + projected[:, :, :3] * a, 0, 255).astype(np.uint8)
    return out


class Smoother:
    def __init__(self, alpha: float = 0.55, beta: float = 0.15):
        self.alpha, self.beta = alpha, beta
        self.pos = None
        self.vel = None

    def update(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, np.float32)
        if self.pos is None:
            self.pos = q.copy()
            self.vel = np.zeros_like(q)
            return self.pos
        pred = self.pos + self.vel
        res = q - pred
        side = float(np.mean([np.linalg.norm(pred[i] - pred[(i + 1) % 4]) for i in range(4)]))
        if float(np.mean(np.linalg.norm(res, axis=1))) > 0.35 * max(side, 1.0):
            self.pos = q.copy()
            self.vel = np.zeros_like(q)
        else:
            self.pos = pred + self.alpha * res
            self.vel = self.vel + self.beta * res
        return self.pos

    def reset(self):
        self.pos = None
        self.vel = None


def _chip_label(word: str, doubtful: bool, count: int) -> str:
    return word + ("?" if doubtful else "") + (f"x{count}" if count > 1 else "")


def _chip_width(label: str, scale: float, arabic: bool) -> int:
    if arabic and HAS_ARABIC:
        return arabic_text_width(label, int(round(20 * scale / 0.58))) + 14
    return cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] + 16


def _text_width(text: str, scale: float, arabic: bool) -> int:
    if arabic and HAS_ARABIC:
        return arabic_text_width(text, int(round(18 * scale / 0.58)))
    return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]


def _wrap_chips(entries: List[dict], first_x: int, limit: int, gap: int = 6) -> List[List[dict]]:
    """Fill chip rows left to right; row one starts after the FOUND label, later rows at the edge."""
    rows: List[List[dict]] = []
    cur: List[dict] = []
    x = first_x
    for e in entries:
        tw = int(e["w"])
        if cur and x + tw > limit:
            rows.append(cur)
            cur, x = [], 10
        cur.append(dict(e, x=x))
        x += tw + gap
    if cur:
        rows.append(cur)
    return rows


def _wrap_words(prefix: str, words: List[str], scale: float, limit: int, arabic: bool) -> List[str]:
    """Break the missing-words label into lines that fit the bar instead of cutting words off."""
    if not words:
        return [prefix]
    lines: List[str] = []
    line = prefix
    for i, wd in enumerate(words):
        piece = ("" if i == 0 else " | ") + wd
        if _text_width(line + piece, scale, arabic) > limit and i > 0:
            lines.append(line)
            line = "    " + wd
        else:
            line += piece
    lines.append(line)
    return lines


def draw_status_bar(frame: np.ndarray, words: List[str], word_colors: Dict[str, Tuple[int, int, int]],
                    hits: List[Hit], state: str, med_fps: float, full_ratio: float,
                    reproj: float, timing_str: str, arabic: bool = False, bent: bool = False) -> np.ndarray:
    W = frame.shape[1]

    found: Dict[str, Tuple[bool, int]] = {}
    for h in hits:
        if h.word not in found:
            found[h.word] = (h.doubtful, 1)
        else:
            found[h.word] = (found[h.word][0] and h.doubtful, found[h.word][1] + 1)

    state_colors = {
        "SEARCH": (0, 210, 255), "LOCK": (255, 200, 60),
        "READ": (255, 160, 255), "TRACK": (80, 240, 100),
        "LOST": (80, 90, 255),
    }
    st_col = state_colors.get(state, (220, 220, 220))

    # Chips for every found word, wrapped onto a second row rather than dropped at the edge.
    chip_rows: List[List[dict]] = []
    chip_scale = 0.58
    for chip_scale in (0.58, 0.50, 0.44):
        entries = []
        for wd in words:
            if wd not in found:
                continue
            doubtful, cnt = found[wd]
            label = _chip_label(wd, doubtful, cnt)
            entries.append({"label": label, "color": word_colors.get(wd, PALETTE[0]),
                            "w": _chip_width(label, chip_scale, arabic)})
        chip_rows = _wrap_chips(entries, 195, W - 10)
        if len(chip_rows) <= 2:
            break
    if not chip_rows:
        chip_rows = []

    missing = [w for w in words if w not in found]
    miss_col = (140, 140, 240) if missing else (100, 245, 120)
    if arabic and HAS_ARABIC:
        prefix = "المفقودة: " if missing else ""
        tail = "" if missing else "- تم إيجاد الكل -"
        miss_scale = 18.0 / 58.0
    else:
        prefix = "NOT FOUND: " if missing else ""
        tail = "" if missing else "- ALL FOUND -"
        miss_scale = 0.55
    miss_lines = _wrap_words(prefix, missing, miss_scale, W - 20, arabic) if missing else [tail]

    row_step, chip_h = 34, 30
    n_rows = max(1, len(chip_rows))
    chips_end = 6 + n_rows * row_step
    miss_base = [chips_end + 22 + i * 20 for i in range(len(miss_lines))]
    state_base = miss_base[-1] + 28
    stages_base = state_base + 22
    bar_h = max(128, stages_base + 12)

    bar = np.full((bar_h, W, 3), (28, 22, 20), np.uint8)
    cv2.line(bar, (0, 0), (W, 0), (95, 95, 95), 2)

    cv2.putText(bar, f"FOUND {len(found)}/{len(words)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

    for ri, row in enumerate(chip_rows):
        y0 = 6 + ri * row_step
        for e in row:
            x, tw = int(e["x"]), int(e["w"])
            cv2.rectangle(bar, (x, y0), (x + tw, y0 + chip_h), e["color"], -1)
            cv2.rectangle(bar, (x, y0), (x + tw, y0 + chip_h), (255, 255, 255), 1)
            if arabic and HAS_ARABIC:
                bar = put_arabic(bar, e["label"], x + 6, y0 + 5,
                                 max(12, int(round(18 * chip_scale / 0.58))), (255, 255, 255))
            else:
                cv2.putText(bar, e["label"], (x + 8, y0 + 21), cv2.FONT_HERSHEY_SIMPLEX,
                            chip_scale, (255, 255, 255), 2, cv2.LINE_AA)

    for i, line in enumerate(miss_lines):
        if arabic and HAS_ARABIC:
            bar = put_arabic(bar, line, 10, miss_base[i] - 16, 18, miss_col)
        else:
            cv2.putText(bar, line, (10, miss_base[i]), cv2.FONT_HERSHEY_SIMPLEX, 0.55, miss_col, 1, cv2.LINE_AA)

    mode_tag = f"{'AR' if arabic else 'EN'}{'+BENT' if bent else ''}"
    cv2.putText(bar, f"STATE: {state}", (10, state_base), cv2.FONT_HERSHEY_SIMPLEX, 0.56, st_col, 2, cv2.LINE_AA)
    # A frame without a grid is rejected by the state machine. Say so on screen instead of
    # leaving the state to speak for itself: no grid in view is a normal, expected rejection.
    (state_w, _), _ = cv2.getTextSize(f"STATE: {state}", cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
    metrics_x = max(165, 10 + state_w + 150)
    if state == "SEARCH":
        msg_x = 10 + state_w + 18
        if arabic and HAS_ARABIC:
            bar = put_arabic(bar, "لا توجد شبكة", msg_x, state_base - 17, 19, (0, 210, 255))
            metrics_x = msg_x + 118
        else:
            cv2.putText(bar, "NO GRID", (msg_x, state_base), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 210, 255), 2, cv2.LINE_AA)
            (msg_w, _), _ = cv2.getTextSize("NO GRID", cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            metrics_x = msg_x + msg_w + 18
    metrics = f"|  MedFPS {med_fps:.1f}  |  FullDetect {full_ratio * 100:.1f}%  |  Track residual {reproj:.2f}px  |  Mode {mode_tag}"
    cv2.putText(bar, metrics, (metrics_x, state_base), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 235, 200), 1, cv2.LINE_AA)
    cv2.putText(bar, f"Stages: {timing_str}  |  [q]uit [Space]pause [s]nap [r]eset [d]ebug [n]ext [b]ent [t]une [e]val",
                (10, stages_base), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 185, 195), 1, cv2.LINE_AA)
    out = frame.copy()
    if out.shape[0] >= bar_h:
        # Blend the panel into the input image without resizing or moving its pixels.
        out[-bar_h:] = cv2.addWeighted(out[-bar_h:], 0.15, bar, 0.85, 0.0)
        return out
    return np.vstack([frame, bar])


class PipelineView:
    def __init__(self, name: str = "AR Pipeline Debug"):
        self.name = name
        self.opened = False

    def show(self, tiles: List[Tuple[str, np.ndarray]]):
        if not tiles:
            return
        if not self.opened:
            cv2.namedWindow(self.name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.name, 1020, 720)
            self.opened = True
        TW, TH = 320, 230
        cols = 3
        rows = (len(tiles) + cols - 1) // cols
        canvas = np.full((rows * (TH + 22), cols * TW, 3), (18, 18, 18), np.uint8)
        for i, (title, t) in enumerate(tiles):
            r, c = divmod(i, cols)
            if t is None or not isinstance(t, np.ndarray):
                continue
            if t.ndim == 2:
                t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
            t = cv2.resize(t, (TW, TH))
            y0, x0 = r * (TH + 22), c * TW
            canvas[y0:y0 + TH, x0:x0 + TW] = t
            cv2.putText(canvas, str(title), (x0 + 5, y0 + TH + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 255, 120), 1, cv2.LINE_AA)
        cv2.imshow(self.name, canvas)

    def close(self):
        if self.opened:
            try:
                cv2.destroyWindow(self.name)
            except cv2.error:
                pass
            self.opened = False
