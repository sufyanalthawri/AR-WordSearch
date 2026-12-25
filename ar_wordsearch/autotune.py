
import time
from collections import Counter
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import F_NAMES, M_NAMES, T_NAMES, FILTER_NONE, FILTER_GAUSSIAN, FILTER_MEDIAN, FILTER_BILATERAL


def gen_configs(arabic: bool = False) -> List[tuple]:
    """Every configuration the tuner tries: (filter, threshold, edge, morph, k, detect)."""
    cfgs = []
    morphs = ((0, 3), (4, 3)) if arabic else ((0, 3), (4, 3), (3, 3))
    for f in (FILTER_NONE, FILTER_GAUSSIAN, FILTER_MEDIAN, FILTER_BILATERAL):
        for t in range(len(T_NAMES)):
            for m, k in morphs:
                cfgs.append((f, t, 0, m, k, 0))
    return cfgs


def cfg_name(cfg: tuple) -> str:
    f, t, e, m, k, d = cfg
    return f"F{f}:{F_NAMES[f][:4]} T{t}:{T_NAMES[t][:5]} E{e} M{m}:{M_NAMES[m][:4]}K{k}{' BG' if d else ''}"


class AutoTuner:
    """Time-boxed search for the configuration that reads the sheet best on this scene."""

    def __init__(self, configs, duration: float = 4.0, chunk: int = 3, words=None,
                 arabic: bool = False, ops=None):
        self.configs = configs
        self.duration = duration
        self.chunk = chunk
        self.words = words or []
        self.arabic = arabic
        # The pipeline pieces it measures with. Passed in so this module imports nothing from
        # the app and cannot create an import cycle.
        self.ops = ops or {}
        self.start = time.time()
        self.cursor = 0
        self.agg = {c: [] for c in configs}
        self.done_flag = False
        self.best = None

    def evaluate(self, frame, gsmall, cfg):
        o = self.ops
        try:
            b, _ = o["make_binary"](gsmall, cfg)
            res = o["detect_grid"](b, gsmall, arabic=self.arabic)
            if res is None:
                return None
            quad, rows, cols = res
            H, _ = o["homography"](quad, cols * 64, rows * 64)
            if H is None:
                return None
            cg = o["warp_perspective"](gsmall, H, (cols * 64, rows * 64))
            mat, _, _ = o["read_canvas"](cg, rows, cols, 64, self.arabic)
            read_cnt = sum(1 for row in mat for ch in row if ch != "?")
            if read_cnt < 0.70 * rows * cols:
                return None
            hits = len(o["search_exact"](mat, self.words, self.arabic)) if self.words else 0
            hits_sc = min(1.0, hits / float(max(1, len(self.words))))
            w = o["warp_perspective"](b, H, (cols * 64, rows * 64))
            nl = o["count_letters"](w)
            cons = 1.0 - min(1.0, abs(rows * cols - nl) / float(max(rows * cols, 1)))
            fill = o["grid_fill"](w, rows, cols)
            score = 0.25 * cons + 0.15 * fill + 0.60 * hits_sc
            return (rows, cols, score, hits)
        except Exception:
            return None

    def step(self, frame, gsmall):
        if time.time() - self.start >= self.duration:
            self._finalize()
            return
        for _ in range(self.chunk):
            cfg = self.configs[self.cursor % len(self.configs)]
            self.cursor += 1
            r = self.evaluate(frame, gsmall, cfg)
            if r is not None:
                self.agg[cfg].append(r)

    def _finalize(self):
        best_cfg, best_sc = None, -1.0
        for cfg, rs in self.agg.items():
            if not rs:
                continue
            dims = Counter((r[0], r[1]) for r in rs)
            _, mc = dims.most_common(1)[0]
            sc = float(np.mean([r[2] for r in rs])) * (0.5 + 0.5 * mc / len(rs))
            if sc > best_sc:
                best_sc, best_cfg = sc, cfg
        self.best = (best_cfg, best_sc) if best_cfg else (self.configs[0], 0.0)
        self.done_flag = True

    def done(self) -> bool:
        return self.done_flag

    def render(self, w: int = 740, h: int = 380) -> np.ndarray:
        img = np.full((h, w, 3), (25, 25, 25), np.uint8)
        cv2.putText(img, "AUTO-TUNING (filter x threshold x morphology)", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
        prog = min(1.0, (time.time() - self.start) / max(self.duration, 0.1))
        cv2.rectangle(img, (12, 42), (12 + int((w - 24) * prog), 54), (60, 210, 60), -1)
        ranked = sorted(
            [(float(np.mean([r[2] for r in rs])), cfg, rs[0][0], rs[0][1], rs[0][3])
             for cfg, rs in self.agg.items() if rs],
            reverse=True,
        )
        y = 88
        for sc, cfg, rr, cc, hits in ranked[:8]:
            cv2.putText(img, f"{cfg_name(cfg)} -> {rr}x{cc} exact={hits} score={sc:.2f}",
                        (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 255, 200), 1)
            y += 28
        return img
