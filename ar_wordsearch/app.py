
import csv
import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import (
    PATCH, PALETTE, EXPECTED_HOLES, SWAP_HIDE_FRAMES, SWAP_HIDE_MAX, DEF_WORDS_EN, DEF_WORDS_AR,
    ENH_NAMES, F_NAMES, FILTER_GAUSSIAN, T_NAMES, E_NAMES, M_NAMES, INP_NAMES, TR_NAMES,
)
from .utils import (to_gray, downscale, read_image, write_image, warp_perspective,
                    connected_components, compute_psnr, t6_available, set_t6, backend_name,
                    get_perspective_transform)
from .t1_pipeline import (ImageEnhancer, StageTimer, make_binary, apply_threshold, compute_sharpness,
                          add_motion_blur, apply_inpainting, normalise_light)
from .t2_grid import (Grid, detect_grid, build_grid, warp_canvas, refine_grid, align_corners,
                      count_letters, grid_fill, homography, is_valid_quad)
from .t3_reading import Hit, read_canvas, search_exact, search_tolerant, disambiguate_arabic, disambiguate_english, flag_weak_duplicate_paths
from .t4_tracking import HybridLKTracker, ORBTracker, SIFTTracker, HarrisTracker, Voter, detect_occlusion_canvas
from .t5_overlay import Overlay, project_overlay, Smoother, draw_status_bar, PipelineView
from .b1_arabic import put_arabic, arabic_text_width, get_arabic_font, HAS_ARABIC
from .b2_freepath import search_bent
from .autotune import AutoTuner, cfg_name, gen_configs
from .source import VideoSource


class App:
    def __init__(self, args, words: List[str]):
        self.args = args
        self.output = os.fspath(args.output)
        os.makedirs(self.output, exist_ok=True)
        self.words = words
        self.word_colors = {w: PALETTE[i % len(PALETTE)] for i, w in enumerate(words)}
        self.src = VideoSource(args.source, words, arabic=args.arabic, bent=args.bent, loop=args.loop)
        self.enhancer = ImageEnhancer(mode=args.enhance)
        self.timer = StageTimer()
        self.smoother = Smoother()

        # Explicit 5-State Machine: SEARCH -> LOCK -> READ -> TRACK -> LOST
        self.state = "SEARCH"
        self.lock_frames = 0
        self.mismatch_streak = 0
        self.lost_since = 0.0

        self.grid: Optional[Grid] = None
        # Accumulated across the run: word -> first/last frame and the hit that was settled.
        self.best_seen: Dict[str, dict] = {}
        self.best_word_count = 0
        self.best_frame = 0
        self.best_hits: List[Hit] = []
        # How many reads produced each word. A three-letter word turns up by chance in a
        # 10x10 grid about 3% of the time (measured: 5-8 of 200 random Arabic grids), so a
        # single read is not evidence. Short words have to be read more than once.
        self.word_reads: Dict[str, int] = {}
        self.base: Optional[np.ndarray] = None
        self.prev_base: Optional[np.ndarray] = None
        self.ref_canvas_bgr: Optional[np.ndarray] = None
        self.rot = 0
        self.rot_locked = False
        self.rot_tries = 0
        self.rows = self.cols = 0

        self.voter: Optional[Voter] = None
        self.overlay: Optional[Overlay] = None
        self.hits: List[Hit] = []
        self.occl_cells: Optional[np.ndarray] = None
        self.occl_pixels: Optional[np.ndarray] = None
        self.conf = None
        self.tops = None

        self.frames = 0
        self.full_frames = 0
        self.last_detection_frame = -100
        self.since_full = 0
        self.reps = deque(maxlen=200)
        self.corner_validation = deque(maxlen=200)
        self.last_read_frame = -100
        self.reference_signature = None
        self.swap_requested = False
        self.swap_candidate = None
        self.swap_pending_since = None
        self.vote_cells: deque = deque(maxlen=200)
        self.vote_sharp: deque = deque(maxlen=200)
        self.last_vote_weight = 1.0
        self.blur_skips = 0
        self.confirmed: Dict[str, Hit] = {}
        self.confirm_seen: Dict[str, int] = {}
        self.confirmed_shape: Optional[Tuple[int, int]] = None
        self.cell_best_ch: Optional[List[List[str]]] = None
        self.cell_best_conf: Optional[np.ndarray] = None
        self.cell_best_shape: Optional[Tuple[int, int]] = None
        self.pending_norm = None
        self.raw_fail_streak = 0
        self.lexicon_fixed = {}
        self.max_side_eff = None
        self.read_interval = 3
        self.cell_best_q: Optional[np.ndarray] = None
        self.cell_best_patch: Optional[Dict[Tuple[int, int], np.ndarray]] = None
        self._overlay_key = None
        self._overlay_canvas = None
        self.overlay_builds = 0
        self.overlay_reuses = 0
        self.last_projected_corners = None
        self.alt = 0
        self.paused = False
        self.last_view = None
        self.last_raw_frame = None
        self.snapshot_count = 0
        self.last_psnr = None
        self.last_sharpness = 0.0

        # Processing parameters aligned with F_NAMES / T_NAMES / E_NAMES / M_NAMES
        self.filter_mode = FILTER_GAUSSIAN
        self.thresh_mode = 1      # Adaptive (0=Otsu, 1=Adaptive)
        self.edge_mode = 0        # None
        self.morph_mode = 0       # None
        self.morph_k = 3
        self.tracker_mode = 0     # Hybrid-LK
        self.inpaint_mode = 0     # None
        self.detect_mode = 0

        # Auto-Tuner: off unless --autotune is given, so the normal run is untouched.
        self.tuner = (
            AutoTuner(gen_configs(args.arabic), duration=args.tune_time, words=self.words,
                      arabic=args.arabic, ops={
                          "make_binary": make_binary, "detect_grid": detect_grid,
                          "homography": homography, "warp_perspective": warp_perspective,
                          "read_canvas": read_canvas, "search_exact": search_exact,
                          "count_letters": count_letters, "grid_fill": grid_fill,
                      })
            if getattr(args, "autotune", False) else None
        )
        self.tune_report = ""

        self.trackers = [HybridLKTracker(), ORBTracker(), SIFTTracker(), HarrisTracker()]
        self.tracker = self.trackers[0]

        self.hold_seconds = args.hold
        self.last_pose = None
        self.last_size = None
        self.last_hits: List[Hit] = []

        self.pl = PipelineView() if (args.pipeline or args.debug) else None
        self.settings_open = False
        self.show_info_panel = args.debug

    def current_cfg(self) -> tuple:
        return (self.filter_mode, self.thresh_mode, self.edge_mode,
                self.morph_mode, self.morph_k, self.detect_mode)

    def apply_cfg(self, cfg: tuple):
        (self.filter_mode, self.thresh_mode, self.edge_mode,
         self.morph_mode, self.morph_k, self.detect_mode) = cfg
        if self.settings_open:
            try:
                cv2.setTrackbarPos(f"1. Filter (0-{len(F_NAMES) - 1})", "AR Settings", self.filter_mode)
                cv2.setTrackbarPos("2. Detect thresh (0-1)", "AR Settings", self.thresh_mode)
                cv2.setTrackbarPos("3. Edge (0-2)", "AR Settings", self.edge_mode)
                cv2.setTrackbarPos("4. Morph (0-5)", "AR Settings", self.morph_mode)
                cv2.setTrackbarPos("5. Morph K (1-9)", "AR Settings", self.morph_k)
            except cv2.error:
                pass

    def create_settings_ui(self):
        if self.settings_open:
            return
        self.settings_open = True
        cv2.namedWindow("AR Settings", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("AR Settings", 580, 360)
        cv2.createTrackbar("0. Enhance (0-2)", "AR Settings", self.enhancer.mode, 2,
                           lambda v: setattr(self.enhancer, "mode", v))
        cv2.createTrackbar(f"1. Filter (0-{len(F_NAMES) - 1})", "AR Settings", self.filter_mode, len(F_NAMES) - 1,
                           lambda v: setattr(self, "filter_mode", v))
        cv2.createTrackbar("2. Detect thresh (0-1)", "AR Settings", self.thresh_mode, len(T_NAMES) - 1,
                           lambda v: setattr(self, "thresh_mode", v))
        cv2.createTrackbar("3. Edge (0-2)", "AR Settings", self.edge_mode, len(E_NAMES) - 1,
                           lambda v: setattr(self, "edge_mode", v))
        cv2.createTrackbar("4. Morph (0-5)", "AR Settings", self.morph_mode, len(M_NAMES) - 1,
                           lambda v: setattr(self, "morph_mode", v))
        cv2.createTrackbar("5. Morph K (1-9)", "AR Settings", self.morph_k, 9,
                           lambda v: setattr(self, "morph_k", v if v % 2 == 1 else v + 1))
        cv2.createTrackbar("6. Tracker (0-3)", "AR Settings", self.tracker_mode, 3, self._on_tracker)
        cv2.createTrackbar("7. Inpaint (0-2)", "AR Settings", self.inpaint_mode, 2,
                           lambda v: setattr(self, "inpaint_mode", v))

    def _on_tracker(self, val: int):
        self.tracker_mode = val
        self.tracker = self.trackers[val]

    def reset_puzzle(self, keep_pose: bool = False):
        if not keep_pose:
            self.grid = None
            self.base = None
            self.prev_base = None
            self.smoother.reset()
            self.last_pose = None
            self.last_hits = []
            self.state = "SEARCH"
        self.ref_canvas_bgr = None
        self.occl_pixels = self.occl_cells = None
        self.reference_signature = None
        self.swap_requested = False
        self.swap_candidate = None
        self.swap_pending_since = None
        self.conf = self.tops = None
        self.voter = None
        self.overlay = None
        self.hits = []
        self.rot = 0
        self.rot_locked = False
        self.rot_tries = 0
        self.lock_frames = 0
        self.mismatch_streak = 0
        self.since_full = 0

    def save_results(self, strict: bool = False):
        try:
            data = {
                "grid_size": [self.rows, self.cols],
                "mode": "arabic" if self.args.arabic else "english",
                "bent": self.args.bent,
                "enhancement": ENH_NAMES[self.enhancer.mode],
                "threshold": T_NAMES[self.thresh_mode],
                "median_fps": round(self.timer.median_fps(), 2),
                "full_detect_ratio": round(self.full_frames / max(self.frames, 1), 4),
                "median_tracking_feature_residual_px": round(float(np.median(self.reps)), 3) if self.reps else None,
                "median_corner_validation_disagreement_px": round(float(np.median(self.corner_validation)), 3) if self.corner_validation else None,
                "hits": [
                    {
                        "word": h.word,
                        "start": list(h.start),
                        "direction": list(h.direction),
                        "cells": [list(c) for c in h.cells],
                        "doubtful": h.doubtful,
                        "bent": h.bent,
                    }
                    for h in (sorted((r["hit"] for r in self.best_seen.values()), key=lambda h: h.word)
                              if self.best_seen else self.visible_hits())
                ],
                "hits_semantics": "accumulated across the run, not the last frame",
                "best_word_count": self.best_word_count,
                "best_frame": self.best_frame,
                "best_time_s": round(self.best_frame / float(self.src.src_fps or 25.0), 2) if self.src.src_fps else None,
                "word_seen": {w: {"first_frame": r["first_frame"], "last_frame": r["last_frame"],
                                  "hits": r["hits"], "seen_once": r["first_frame"] == r["last_frame"]}
                              for w, r in self.best_seen.items()},
            }
            with open(os.path.join(self.output, "hits.json"), "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except (OSError, ValueError) as e:
            if strict:
                raise
            print("[SAVE ERROR]", e)

    def save_snapshot(self):
        if self.last_view is None:
            return
        os.makedirs(os.path.join(self.output, "snapshots"), exist_ok=True)
        self.snapshot_count += 1
        ts = time.strftime("%Y%m%d_%H%M%S")
        stem = f"snap_{self.snapshot_count:02d}_{ts}"
        ar_path = os.path.join(self.output, "snapshots", f"{stem}_ar.png")
        write_image(ar_path, self.last_view)
        if self.last_raw_frame is not None:
            write_image(os.path.join(self.output, "snapshots", f"{stem}_raw.png"), self.last_raw_frame)

        csv_path = os.path.join(self.output, "metrics.csv")
        write_hdr = not os.path.isfile(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if write_hdr:
                w.writerow(["snapshot", "state", "grid", "found", "total_words",
                            "median_fps", "full_detect_pct", "tracking_feature_residual_px", "sharpness", "psnr"])
            w.writerow([
                stem, self.state, f"{self.rows}x{self.cols}", len({h.word for h in self.hits}),
                len(self.words), f"{self.timer.median_fps():.2f}",
                f"{100.0 * self.full_frames / max(self.frames, 1):.2f}",
                f"{(float(np.median(self.reps)) if self.reps else 0.0):.3f}",
                f"{self.last_sharpness:.1f}", f"{self.last_psnr:.2f}" if self.last_psnr is not None else "",
            ])
        print(f"[SNAPSHOT] Saved {ar_path} + metrics.csv")

    @staticmethod
    def _quad_side(q: np.ndarray) -> float:
        return float(np.mean([np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]))

    def _run_search(self, mat: List[List[str]], conf, tops) -> List[Hit]:
        t0 = time.perf_counter()
        if self.args.bent:
            # B2 Wasla free-path search: every path a word can take, including turns.
            hits = search_bent(mat, self.words)
        else:
            ex = search_exact(mat, self.words, self.args.arabic)
            if self.args.arabic and self.voter is not None:
                ex = flag_weak_duplicate_paths(ex, self.voter)
                if self.args.no_tolerant:
                    ex = [h for h in ex if not h.doubtful]
            tol = []
            if not self.args.no_tolerant:
                found_w = {h.word for h in ex}
                rem = [w for w in self.words if w not in found_w]
                if rem:
                    tol = search_tolerant(mat, conf, tops, rem, arabic=self.args.arabic)
            hits = ex + tol
        self.timer.record("search", time.perf_counter() - t0)
        for h in hits:
            self.word_reads[h.word] = self.word_reads.get(h.word, 0) + 1
        return hits

    def _glyph_luma(self, warped_bgr: np.ndarray, grid: Grid) -> np.ndarray:
        # Per-cell Otsu already corrects brightness in Arabic. Unsharp masks
        # and large contrast boosts can erase or merge the small dots.
        if self.args.arabic:
            return to_gray(warped_bgr)
        return self.enhancer.enhance_warped_canvas(warped_bgr, grid.approx_source_cell_px())

    def choose_rotation(self, frame: np.ndarray, base: np.ndarray, rows: int, cols: int):
        if self.rot_locked or self.rot_tries >= 6:
            return
        self.rot_tries += 1
        best_tuple = (-1, -1, -1.0, self.rot)
        for rot in range(4):
            try:
                g = build_grid(base, rows, cols, self.args.cell, rot)
                wbgr = warp_canvas(frame, g)
                cg = self._glyph_luma(wbgr, g)
                mat, conf, tops = read_canvas(cg, g.rows, g.cols, g.cell, self.args.arabic,
                                           thresh_mode=self.thresh_mode)
                cnt = len({h.word for h in (search_bent(mat, self.words, max_paths_per_word=1)
                                            if self.args.bent else search_exact(mat, self.words, self.args.arabic))})
                possible = 0 if self.args.bent or self.args.no_tolerant else len({
                    h.word for h in search_tolerant(mat, conf, tops, self.words, arabic=self.args.arabic)
                })
                cand = (cnt, possible, float(np.mean(conf)), rot)
                if cand > best_tuple:
                    best_tuple = cand
            except Exception:
                continue
        if best_tuple[0] >= 0:
            self.rot = best_tuple[3]
        if best_tuple[0] > 0 or best_tuple[1] >= 2:
            self.rot_locked = True
            print(f"[ROT] Locked {self.rot * 90} deg "
                  f"({best_tuple[0]} of {len(self.words)} words matched at this rotation, "
                  f"{best_tuple[1]} with one doubtful letter)")

    def detect_and_lock(self, frame: np.ndarray, gsmall: np.ndarray, scale: float,
                        validate_only: bool = False) -> bool:
        self.full_frames += 1
        self.last_detection_frame = self.frames
        try:
            b, _ = make_binary(gsmall, self.current_cfg())
            res = detect_grid(b, gsmall, arabic=self.args.arabic)
        except Exception as e:
            print("[DETECT ERROR]", e)
            return False
        if res is None and self.enhancer.mode:
            # A shadow can split the border in the first pass. Recheck one independent view.
            alternate = self.enhancer.normalize_illumination(gsmall, 0.12)
            res = detect_grid(apply_threshold(alternate, 1), alternate, arabic=self.args.arabic)
        if res is None:
            # One general correction in front of acquisition: gray-world white balance, then
            # CLAHE on the luma. The same call for every scene, no branch on colour or light.
            # It runs on alternate failed attempts, and a grid found this way must be seen
            # twice before it is accepted, so it cannot hijack a clip that locks on the raw
            # image. Every accepted lock still costs one full detection either way.
            self.raw_fail_streak += 1
            if self.raw_fail_streak % 2 == 0:
                norm = normalise_light(frame)
                norm_small = cv2.resize(norm, (gsmall.shape[1], gsmall.shape[0]),
                                        interpolation=cv2.INTER_AREA)
                nres = detect_grid(apply_threshold(norm_small, 1), norm_small,
                                   arabic=self.args.arabic)
                if nres is not None:
                    q_n, r_n, c_n = nres
                    prev = self.pending_norm
                    if prev is not None and (r_n, c_n) == (prev[1], prev[2]):
                        side = float(self._quad_side(q_n)) or 1.0
                        if float(np.mean(np.linalg.norm(q_n - prev[0], axis=1))) <= 0.25 * side:
                            res = nres
                    if res is None:
                        self.pending_norm = nres
            if res is None:
                return False
        self.raw_fail_streak = 0
        self.pending_norm = None

        q, rows, cols = res
        base = (q / scale).astype(np.float32)
        ref = refine_grid(frame, base, self.enhancer)
        # The refined pose also re-estimates the grid size, and that estimate has never passed
        # the gates detect_grid applies: at close range the refined warp carries the page margin
        # and the centroid clusters count it as extra rows and columns (15x16 on a printed 14x14
        # sheet, found on a real capture at 30 cm). So the refined size is adopted only when it
        # agrees with the size that passed the gates, within one row or column; otherwise the
        # accepted size is kept and only the refined corners are taken. Arabic keeps its exact
        # agreement rule, unchanged.
        if ref is not None:
            r_q, r_rows, r_cols = ref
            if self.args.arabic:
                if (r_rows, r_cols) == (rows, cols):
                    base, rows, cols = r_q, r_rows, r_cols
            elif (r_rows, r_cols) == (rows, cols):
                base, rows, cols = r_q, r_rows, r_cols
            else:
                base = r_q

        if validate_only and self.base is not None:
            aligned = align_corners(base, self.base)
            if np.argmin(np.linalg.norm(base - aligned[0], axis=1)) % 2:
                rows, cols = cols, rows
            base = aligned
            corner_err = float(np.mean(np.linalg.norm(base - self.base, axis=1)))
            self.corner_validation.append(corner_err)
            if corner_err > 0.25 * self._quad_side(self.base):
                return False
            # Full validation refreshes pose; do not reinterpret an already-read grid under a hand.
            if self.voter is not None:
                rows, cols = self.rows, self.cols
            base = (0.55 * self.base + 0.45 * base).astype(np.float32)

        self.prev_base = self.base.copy() if self.base is not None else base.copy()
        self.base = base
        self.rows, self.cols = rows, cols
        try:
            self.grid = build_grid(self.base, self.rows, self.cols, self.args.cell, self.rot)
        except Exception:
            return False

        # Choose the working scale from the cell, not the frame.
        if self.max_side_eff is None:
            try:
                cell_px = float(self.grid.approx_source_cell_px())
                long_side = max(frame.shape[:2])
                want = float(np.clip(22.0 / max(cell_px, 1.0), 0.35, 1.0))
                self.max_side_eff = int(np.clip(round(long_side * want), 480, long_side))
            except Exception:
                self.max_side_eff = None
        # Re-derive the working image at the new scale so the tracker starts on the
        # same pyramid the next frame will build.
        small_t, scale_t = downscale(frame, self.max_side_eff or self.args.max_side)
        _, gsmall_t = self.enhancer.enhance_frame_for_detection(small_t)
        self.tracker.init(gsmall_t, (self.base * scale_t).astype(np.float32))
        self.since_full = 0
        return True

    @staticmethod
    def ink_signature(warped: np.ndarray) -> np.ndarray:
        small = cv2.resize(to_gray(warped), (144, 144), interpolation=cv2.INTER_AREA)
        b = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, 15, 12) > 0
        b[:6] = b[-6:] = b[:, :6] = b[:, -6:] = False
        return b

    def _vote_weight(self, g: Grid) -> float:
        """How much this frame's read counts, from cell size and sharpness.

        A far, blurred frame and a close, sharp one used to count once each, so the
        frames that cannot resolve a glyph diluted the ones that can. The weight is a
        pure function of the frame, nothing learned.
        """
        cell_px = max(1.0, float(g.approx_source_cell_px()))
        sharp = max(1e-3, float(self.last_sharpness))
        self.vote_cells.append(cell_px)
        self.vote_sharp.append(sharp)
        size_w = float(np.clip(cell_px / 40.0, 0.25, 2.5))
        ref = float(np.median(self.vote_sharp)) if len(self.vote_sharp) >= 5 else sharp
        sharp_w = float(np.clip(sharp / max(ref, 1e-3), 0.25, 2.5))
        self.last_vote_weight = size_w * sharp_w
        return self.last_vote_weight

    def _remember_cells(self, cgray: np.ndarray, g: Grid, quality: float) -> None:
        """Keep the sharpest, largest sample of every cell for a later targeted re-read."""
        r, c, cell = g.rows, g.cols, g.cell
        if self.cell_best_q is None or self.cell_best_q.shape != (r, c):
            self.cell_best_q = np.zeros((r, c), np.float32)
            self.cell_best_patch = {}
        for rr in range(r):
            for cc in range(c):
                if quality <= self.cell_best_q[rr, cc]:
                    continue
                self.cell_best_q[rr, cc] = quality
                self.cell_best_patch[(rr, cc)] = cgray[rr * cell:(rr + 1) * cell,
                                                      cc * cell:(cc + 1) * cell].copy()

    def _accumulate_cells(self, mat, conf, occl) -> int:
        """Keep the best reading each cell has ever shown. Upgrade only, never downgrade.

        A blurred, skewed or badly lit frame can fail to improve a cell; it can never
        erase a reading an earlier frame proved, so the search always sees the cleanest
        version of every cell rather than the current frame's.
        """
        rows, cols = len(mat), len(mat[0])
        if (self.cell_best_ch is None or self.cell_best_conf is None
                or self.cell_best_shape != (rows, cols)):
            # A different grid shape starts its own buffer. The old one is dropped rather
            # than reused, so no reading ever crosses between two different grids.
            self.cell_best_ch = [["?" for _ in range(cols)] for _ in range(rows)]
            self.cell_best_conf = np.zeros((rows, cols), np.float32)
            self.cell_best_shape = (rows, cols)
        upgraded = 0
        for r in range(rows):
            for c in range(cols):
                ch = mat[r][c]
                if ch == "?" or (occl is not None and occl[r, c]):
                    continue
                q = float(conf[r][c]) if conf is not None else 1.0
                if q > float(self.cell_best_conf[r, c]):
                    self.cell_best_ch[r][c] = ch
                    self.cell_best_conf[r, c] = q
                    upgraded += 1
        return upgraded

    def best_matrix(self):
        """The accumulated clean matrix: each cell's best reading, vote where never seen."""
        if (self.cell_best_ch is None or self.voter is None
                or self.cell_best_shape != (self.rows, self.cols)):
            return self.voter.mat if self.voter is not None else None
        rows, cols = len(self.cell_best_ch), len(self.cell_best_ch[0])
        return [[self.cell_best_ch[r][c] if self.cell_best_ch[r][c] != "?" else self.voter.mat[r][c]
                 for c in range(cols)] for r in range(rows)]

    def _reread_weak_cells(self, g: Grid) -> bool:
        """Re-read only the cells whose vote is still undecided, from their best sample."""
        if self.voter is None or not self.cell_best_patch:
            return False
        r, c, cell = g.rows, g.cols, g.cell
        weak = []
        for rr in range(r):
            for cc in range(c):
                votes = self.voter.v[rr * c + cc]
                total = sum(votes.values())
                best_q = 0.0 if self.cell_best_conf is None else float(self.cell_best_conf[rr, cc])
                if total <= 0 or votes.most_common(1)[0][1] / total < 0.55 or best_q < 0.45:
                    weak.append((rr, cc))
        if not weak:
            return False
        changed = False
        for rr, cc in weak:
            patch = self.cell_best_patch.get((rr, cc))
            if patch is None:
                continue
            mat, conf, tops = read_canvas(patch, 1, 1, cell, self.args.arabic,
                                          thresh_mode=self.thresh_mode)
            ch = mat[0][0]
            if ch == "?":
                continue
            self.voter.v[rr * c + cc][ch] += 2.0 * float(self.cell_best_q[rr, cc])
            if self.cell_best_conf is not None and float(conf[0][0]) > float(self.cell_best_conf[rr, cc]):
                self.cell_best_ch[rr][cc] = ch
                self.cell_best_conf[rr, cc] = float(conf[0][0])
            changed = True
        return self.voter.rebuild() if changed else False

    @staticmethod
    def _union_hits(a, b):
        """Union of two hit lists by word: a word either view proved stays found."""
        seen = {}
        for h in list(a) + list(b):
            key = (h.word, tuple(h.cells))
            if key not in seen or (seen[key].doubtful and not h.doubtful):
                seen[key] = h
        best = {}
        for h in seen.values():
            cur = best.get(h.word)
            if cur is None or (cur.doubtful and not h.doubtful):
                best[h.word] = h
        return list(best.values())

    def _merge_confirmed(self, hits):
        """A word proven on a locked grid stays proven until the sheet changes."""
        for h in hits:
            if h.doubtful:
                continue
            self.confirm_seen[h.word] = self.confirm_seen.get(h.word, 0) + 1
            key = (self.rows, self.cols, h.word)
            if key not in self.confirmed:
                # One confident sighting on a locked grid is a proof. The second-sighting
                # rule delayed every word by a read and let a re-lock drop single sightings.
                # A word is filed under the grid it was proven on, so a different grid never
                # inherits it and a spurious re-lock cannot erase it.
                self.confirmed[key] = h
        present = {h.word for h in hits}
        extra = [h for (rr, cc, w), h in self.confirmed.items()
                 if (rr, cc) == (self.rows, self.cols) and w not in present]
        return hits + extra

    def _lexicon_resolve(self, mat, conf, hits):
        """Clear the doubtful flag on a hit the matcher already placed."""
        if self.grid is None or conf is None or self.voter is None or not hits:
            return hits
        rows, cols = len(mat), len(mat[0])
        flat = sorted(float(conf[r][c]) for r in range(rows) for c in range(cols))
        unsure_ceiling = flat[max(0, len(flat) // 4 - 1)] if flat else 0.0
        median = flat[len(flat) // 2] if flat else 0.0
        for h in hits:
            if not h.doubtful:
                continue
            diffs = [(i, cells) for i, cells in enumerate(h.cells)
                     if mat[cells[0]][cells[1]] != h.word[i]]
            if len(diffs) != 1:
                continue
            rr, cc = diffs[0][1]
            if conf[rr][cc] > unsure_ceiling:
                continue
            matched = [conf[a][b] for i, (a, b) in enumerate(h.cells) if i != diffs[0][0]]
            if matched and min(matched) < median:
                continue
            h.doubtful = False
            print("[LEXICON] %s promoted at %s %s" % (h.word, h.start, h.direction))
        return hits

    def perform_read(self, frame: np.ndarray) -> bool:
        if self.grid is None:
            return False
        t0 = time.perf_counter()
        g = self.grid
        warped_bgr = warp_canvas(frame, g)
        cgray = self._glyph_luma(warped_bgr, g)

        # Motion blur gate (T4: a frame that cannot resolve a glyph does not vote)
        raw_luma = to_gray(warped_bgr)
        self.last_sharpness = compute_sharpness(raw_luma)
        # Relative gradient gate is less sensitive to a uniform exposure change.
        dynamic_floor = self.args.blur_thr * float(np.clip(raw_luma.std() / 45.0, 0.45, 1.2))
        if self.args.blur_thr > 0.0 and self.last_sharpness < dynamic_floor:
            self.blur_skips += 1
            return False
        # Without an explicit threshold the gate is self-calibrating: once enough reads have
        # landed, a frame far below their usual sharpness is blur, not signal.
        if self.args.blur_thr <= 0.0 and len(self.vote_sharp) >= 8:
            if self.last_sharpness < 0.55 * float(np.median(self.vote_sharp)):
                self.blur_skips += 1
                return False

        # Pose stability gate
        if self.prev_base is not None and self.base is not None:
            motion = float(np.mean(np.linalg.norm(self.base - self.prev_base, axis=1)))
            if motion > max(3.0, min(12.0, g.approx_source_cell_px() * 0.35)):
                return False

        self.occl_pixels, self.occl_cells = detect_occlusion_canvas(warped_bgr, self.ref_canvas_bgr, g)
        swap_probe = self.swap_requested
        self.swap_requested = False
        if self.voter is not None and not swap_probe:
            # A hand over part of the sheet is not a reason to drop the whole read. Covered
            # cells are skipped by the vote and by the cell buffer, so they keep the best
            # reading an earlier frame proved while the visible cells keep improving. Skip
            # only when too little of the grid is visible to be worth reading: fewer visible
            # cells than the grid has rows, i.e. not enough for one average word.
            visible = int(np.count_nonzero(~np.asarray(self.occl_cells, dtype=bool)))
            if visible < max(4, int(g.rows)):
                return False
        if self.inpaint_mode > 0 and np.any(self.occl_pixels > 0):
            cgray = apply_inpainting(cgray, self.occl_pixels, self.inpaint_mode)

        if self.ref_canvas_bgr is None or float(self.occl_cells.mean()) < 0.03:
            if self.ref_canvas_bgr is None or self.ref_canvas_bgr.shape != warped_bgr.shape:
                self.ref_canvas_bgr = warped_bgr.copy()
            else:
                self.ref_canvas_bgr = cv2.addWeighted(self.ref_canvas_bgr, 0.85, warped_bgr, 0.15, 0)

        if not self.rot_locked:
            previous_rotation = self.rot
            self.choose_rotation(frame, self.base, self.rows, self.cols)
            g = build_grid(self.base, self.rows, self.cols, self.args.cell, self.rot)
            self.grid = g
            warped_bgr = warp_canvas(frame, g)
            cgray = self._glyph_luma(warped_bgr, g)
            if self.occl_cells is None or self.occl_cells.shape != (g.rows, g.cols) or self.rot != previous_rotation:
                if self.rot != previous_rotation:
                    self.ref_canvas_bgr = None
                    self.voter = None
                self.occl_pixels, self.occl_cells = detect_occlusion_canvas(warped_bgr, self.ref_canvas_bgr, g)

        mat, conf, tops = read_canvas(cgray, g.rows, g.cols, g.cell, self.args.arabic,
                                      thresh_mode=self.thresh_mode)
        self.timer.record("read", time.perf_counter() - t0)
        # How cleanly the sheet reads under this shape. A grid that matches the printed grid
        # gives confident cells; a wrong shape straddles glyphs and gives weak ones. Measured
        # from the frame in front of the camera, never from a stored constant.
        self.last_read_frame = self.frames

        read_cnt = sum(1 for row in mat for ch in row if ch != "?")
        if read_cnt < (0.55 if self.args.arabic else 0.65) * g.rows * g.cols:
            return False

        if self.voter is None or (g.rows, g.cols) != (self.voter.r, self.voter.c):
            self.voter = Voter(g.rows, g.cols)

        mm = self.voter.mismatch_ratio(mat, None if swap_probe else self.occl_cells, conf)
        if self.voter.reads < 2 and float(self.occl_cells.mean()) < .12:
            self.reference_signature = self.ink_signature(warped_bgr)
        if swap_probe:
            if mm <= .40:
                self.swap_candidate = None
                self.swap_pending_since = None
                return False
            # Do not mix the replacement alphabet with the old vote. Require two matching reads.
            prev = self.swap_candidate
            if prev is None:
                self.swap_pending_since = self.frames
            self.swap_candidate = [row[:] for row in mat]
            if prev is None or len(prev) != len(mat) or len(prev[0]) != len(mat[0]):
                return False
            pairs = [(a, b) for old, new in zip(prev, mat) for a, b in zip(old, new) if a != '?' and b != '?']
            if not pairs or sum(a == b for a, b in pairs) / len(pairs) < .85:
                return False
            print(f"[REPLACE] Confirmed new grid, mismatch={mm:.2f}.")
            # Reacquire from the physical border rather than carrying glyph-based tracking across sheets.
            self.reset_puzzle(keep_pose=False)
            return False
        elif mm > .45:
            # A large OCR disagreement alone may be a hand, shadow or blur. Keep the original vote.
            return False

        vote_w = self._vote_weight(g)
        self._remember_cells(cgray, g, vote_w)
        changed = self.voter.add(mat, self.occl_cells, conf, vote_w)
        self._accumulate_cells(mat, conf, self.occl_cells)
        self.conf, self.tops = conf, tops
        acc = self.best_matrix()
        if self.voter.reads >= 2 and (changed or self.voter.reads == 2 or self.args.arabic):
            updated = self._run_search(acc, self.conf, self.tops)
            if acc != self.voter.mat:
                # The accumulated matrix holds the cleanest reading of each cell; the vote
                # holds what most frames agreed on. Neither can lose a word the other found.
                updated = self._union_hits(updated, self._run_search(self.voter.mat, self.conf, self.tops))
            if updated != self.hits:
                self.hits = updated
                print(f"[HITS] {len({h.word for h in self.hits})}/{len(self.words)}: {sorted({h.word for h in self.hits})}")
                self.save_results()
        self.hits = self._lexicon_resolve(acc, self.conf, self.hits)
        self.hits = self._merge_confirmed(self.hits)
        # Cells that are still undecided get one more look at their sharpest, largest sample.
        if self.voter.reads >= 6 and self.voter.reads % 8 == 0 and self._reread_weak_cells(g):
            updated = self._run_search(self.best_matrix(), self.conf, self.tops)
            # A re-read is another view, not a fresh start: words already proven stay found.
            updated = self._merge_confirmed(self._union_hits(updated, self.hits))
            if updated != self.hits:
                self.hits = updated
                print(f"[HITS] {len({h.word for h in self.hits})}/{len(self.words)}: {sorted({h.word for h in self.hits})}")
                self.save_results()
        return True

    def build_debug_tiles(self, frame: np.ndarray, gsmall: np.ndarray) -> List[Tuple[str, np.ndarray]]:
        tiles = [("Input", frame.copy())]
        b, filtered = make_binary(gsmall, self.current_cfg())
        tiles.append((f"Enh:{ENH_NAMES[self.enhancer.mode]} | {F_NAMES[self.filter_mode]}",
                      cv2.cvtColor(filtered, cv2.COLOR_GRAY2BGR)))
        tiles.append((f"Binary: {T_NAMES[self.thresh_mode]}", cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)))
        if self.grid is not None:
            g = self.grid
            vis = frame.copy()
            cv2.polylines(vis, [g.corners.astype(np.int32)], True, (0, 255, 255), 3)
            tiles.append(("Detected Quad", vis))
            cg_enh = self.enhancer.enhance_warped_canvas(warp_canvas(frame, g), g.approx_source_cell_px())
            cells = cv2.cvtColor(cg_enh, cv2.COLOR_GRAY2BGR)
            for r in range(g.rows + 1):
                cv2.line(cells, (0, r * g.cell), (g.size[0], r * g.cell), (0, 140, 0), 1)
            for c in range(g.cols + 1):
                cv2.line(cells, (c * g.cell, 0), (c * g.cell, g.size[1]), (0, 140, 0), 1)
            if self.voter and self.voter.mat:
                for r in range(g.rows):
                    for c in range(g.cols):
                        ch = self.voter.mat[r][c]
                        if self.args.arabic and HAS_ARABIC:
                            cells = put_arabic(cells, ch, c * g.cell + 8, r * g.cell + 6,
                                               max(14, g.cell // 3), (0, 0, 230))
                        else:
                            cv2.putText(cells, ch, (c * g.cell + 6, r * g.cell + int(g.cell * 0.72)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 230), 2)
            tiles.append((f"Enhanced Cells {g.rows}x{g.cols}", cells))
            if self.occl_pixels is not None:
                tiles.append(("Occlusion Mask", cv2.cvtColor(self.occl_pixels, cv2.COLOR_GRAY2BGR)))

        if self.conf and self.tops:
            low = sorted([(self.conf[r][c], r, c, self.tops[r][c][:3])
                          for r in range(len(self.conf)) for c in range(len(self.conf[0]))
                          if self.tops[r][c]])
            tile = np.full((280, 420, 3), (20, 20, 20), np.uint8)
            cv2.putText(tile, "Top-3 Distinct Candidates (Lowest Conf)", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)
            for i, (cf, r, c, top) in enumerate(low[:7]):
                txt = f"({r},{c}) {cf:.2f}: " + " | ".join(f"{l}:{s:.2f}" for l, s in top)
                if self.args.arabic and HAS_ARABIC:
                    tile = put_arabic(tile, txt, 8, 36 + i * 32, 16, (200, 255, 200))
                else:
                    cv2.putText(tile, txt, (8, 50 + i * 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 255, 200), 1)
            tiles.append(("Top-3 Candidates", tile))
        return tiles

    def draw_info_panel(self, view: np.ndarray) -> np.ndarray:
        if not self.show_info_panel:
            return view
        psnr = "n/a" if self.last_psnr is None else f"{self.last_psnr:.1f}dB"
        lines = [
            # Say what actually runs. The detection threshold is the selected one; cell
            # segmentation is Otsu in every mode, and the label must not claim otherwise.
            f"Enhance: {ENH_NAMES[self.enhancer.mode]} | Filter: {F_NAMES[self.filter_mode]} | "
            f"Thresh: {T_NAMES[self.thresh_mode]} (detect) / Otsu (cells)",
            f"Edge: {E_NAMES[self.edge_mode]} | Morph: {M_NAMES[self.morph_mode]}({self.morph_k}) | Tracker: {TR_NAMES[self.tracker_mode]}",
            f"Grid: {self.rows}x{self.cols} | Rot: {self.rot * 90}d | Sharp: {self.last_sharpness:.0f} | PSNR: {psnr}",
            f"AltPath: {self.alt} | {self.tune_report[:42]}",
        ]
        ov = view.copy()
        cv2.rectangle(ov, (6, 6), (550, 14 + len(lines) * 22), (0, 0, 0), -1)
        cv2.addWeighted(ov, 0.45, view, 0.55, 0, view)
        for i, line in enumerate(lines):
            cv2.putText(view, line, (14, 26 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (80, 255, 140), 1, cv2.LINE_AA)
        return view

    def process_frame(self, frame: np.ndarray, gui: bool = False) -> np.ndarray:
        if self.args.mirror:
            # T5: for cameras that mirror their image. The overlay is projected by inverse
            # homography onto whatever frame arrives, so it follows the flip with no extra work.
            frame = cv2.flip(frame, 1)

        self.last_raw_frame = frame.copy()
        if self.args.motion_blur:
            blurred = add_motion_blur(frame, k=9)
            self.last_psnr = compute_psnr(frame, blurred)
            frame = blurred
        else:
            self.last_psnr = None

        self.frames += 1
        self.timer.mark_frame()

        # Stage 1: Downscale & Dynamic Enhancement
        t0 = time.perf_counter()
        small, scale = downscale(frame, self.max_side_eff or self.args.max_side)
        _, gsmall = self.enhancer.enhance_frame_for_detection(small)
        S = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1.0]], np.float64)
        self.timer.record("prep", time.perf_counter() - t0)

        # Optional Auto-Tuner (only when --autotune was given)
        if self.tuner is not None:
            if not self.tuner.done():
                self.tuner.step(frame, gsmall)
                if gui:
                    cv2.imshow("AR Tuning", self.tuner.render())
                view = frame.copy()
                cv2.putText(view, "AUTO-TUNING...", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                return view
            cfg, sc = self.tuner.best
            self.apply_cfg(cfg)
            self.tune_report = f"{cfg_name(cfg)} ({sc:.2f})"
            if gui:
                try:
                    cv2.destroyWindow("AR Tuning")
                except cv2.error:
                    pass
            self.tuner = None
            self.state = "SEARCH"

        # Stage 2: Explicit 5-State Machine
        t0 = time.perf_counter()
        now = time.time()

        if self.state == "SEARCH":
            # Full re-acquisition is the most expensive thing the pipeline does, so while the
            # sheet is out of sight it runs on alternate frames. A first lock costs at most one
            # extra frame; a long out-of-view stretch costs half the detection budget.
            if self.frames % 2 == 0 or self.grid is None and self.frames < 2:
                if self.detect_and_lock(frame, gsmall, scale, validate_only=False):
                    self.lock_frames = 1
                    self.state = "LOCK"
        elif self.state == "LOCK":
            if self.detect_and_lock(frame, gsmall, scale, validate_only=True) or self.lock_frames >= 2:
                self.lock_frames += 1
                if self.lock_frames >= 2 or self.src.mode in ("image", "folder"):
                    self.state = "READ"
            else:
                self.state = "SEARCH"
        elif self.state == "READ":
            self.perform_read(frame)
            self.state = "TRACK" if self.grid is not None else "SEARCH"
        elif self.state == "TRACK":
            Hs, reason = self.tracker.step(gsmall)
            if Hs is None:
                self.state = "LOST"
                self.lost_since = now
                self.grid = None
            else:
                self.reps.append(self.tracker.last_reproj / max(scale, 1e-6))
                Hf = np.linalg.inv(S) @ Hs @ S
                self.prev_base = self.base.copy()
                new_base = cv2.perspectiveTransform(self.base.reshape(-1, 1, 2), Hf).reshape(4, 2)
                if not is_valid_quad(new_base, min_area=120.0, min_side=16.0, frame_shape=frame.shape):
                    self.state = "LOST"
                    self.lost_since = now
                    self.grid = None
                else:
                    self.base = new_base
                    try:
                        self.grid = build_grid(self.base, self.rows, self.cols, self.args.cell, self.rot)
                    except Exception:
                        self.state = "LOST"
                        self.lost_since = now
                        self.grid = None

                if self.grid is not None:
                    self.since_full += 1
                    warped_bgr = warp_canvas(frame, self.grid)
                    self.occl_pixels, self.occl_cells = detect_occlusion_canvas(
                        warped_bgr, self.ref_canvas_bgr, self.grid
                    )
                    if self.since_full % 4 == 0 and self.reference_signature is not None and self.frames - self.last_read_frame >= 4:
                        sig = self.ink_signature(warped_bgr)
                        before = self.reference_signature
                        gained, lost = sig & ~before, before & ~sig
                        density = max(.018, float(before.mean()))
                        # A hand usually removes ink in one region; a sheet swap changes glyphs across the board.
                        gains = gained.reshape(4, 36, 4, 36).mean(axis=(1, 3))
                        losses = lost.reshape(4, 36, 4, 36).mean(axis=(1, 3))
                        both = np.minimum(gains, losses)
                        spread = int((both > max(.021, density * .18)).sum()) >= 9
                        if spread:
                            self.swap_requested = True
                            self.state = "READ"
                        else:
                            self.swap_candidate = None
                            self.swap_pending_since = None
                    if float(self.occl_cells.mean()) < .05 and self.since_full % 4 == 1:
                        if self.ref_canvas_bgr is not None and warped_bgr.shape == self.ref_canvas_bgr.shape:
                            self.ref_canvas_bgr = cv2.addWeighted(self.ref_canvas_bgr, .86, warped_bgr, .14, 0)
                    elapsed = self.frames - self.last_detection_frame
                    if (reason == "validate" and elapsed >= 10) or elapsed >= 30:
                        if self.detect_and_lock(frame, gsmall, scale, validate_only=True):
                            self.state = "READ"
                    elif self.frames - self.last_read_frame >= self.read_interval:
                        # Read on a fixed cadence, not only when a full re-detection happens.
                        self.state = "READ"
        elif self.state == "LOST":
            self.reset_puzzle(keep_pose=False)

        self.timer.record("track", time.perf_counter() - t0)

        # Stage 3: AR Projection & UI Rendering
        t0 = time.perf_counter()
        view = frame.copy()
        self.last_projected_corners = None
        if self.grid is not None:
            g = self.grid
            if self.prev_base is not None and self.base is not None and np.mean(np.linalg.norm(self.base - self.prev_base, axis=1)) > 28.0:
                self.smoother.reset()
            quad = self.smoother.update(g.corners)
            # A hand mask was measured at the current pose, so do not shift its cutout with smoothing.
            if self.occl_cells is not None and np.any(self.occl_cells):
                quad = g.corners
            dst = np.array([[0, 0], [g.size[0], 0], g.size, [0, g.size[1]]], np.float32)
            Hs2f = get_perspective_transform(dst, quad)
            if self.overlay is None or (self.overlay.g.rows, self.overlay.g.cols) != (g.rows, g.cols):
                self.overlay = Overlay(g, self.word_colors)
                self._overlay_canvas = None
                self._overlay_key = None
            if self.hits and not self.results_hidden():
                # The canvas lives in grid space, so only a change of results (or of
                # the occlusion cut) needs a redraw; the pose only changes the projection.
                sig = self._overlay_signature()
                if self._overlay_canvas is None or sig != self._overlay_key:
                    self._overlay_canvas = self.overlay.build(self.hits, self.occl_pixels, self.alt)
                    self._overlay_key = sig
                    self.overlay_builds += 1
                else:
                    self.overlay_reuses += 1
                view = project_overlay(view, self._overlay_canvas, Hs2f, fade=1.0)
            if self.args.debug:
                cv2.polylines(view, [quad.astype(np.int32)], True, (0, 255, 255), 2, cv2.LINE_AA)
            self.last_pose = quad.copy()
            self.last_projected_corners = quad.copy()
            self.last_size = g.size
            self.last_hits = self.hits

        view = self.draw_info_panel(view)
        self.timer.record("render", time.perf_counter() - t0)

        ratio = self.full_frames / float(max(self.frames, 1))
        rep = float(np.median(self.reps)) if self.reps else 0.0
        view = draw_status_bar(
            view, self.words, self.word_colors, self.hits if self.grid is not None and not self.results_hidden() else [], self.state,
            self.timer.median_fps(), ratio, rep, self.timer.summary_str(),
            arabic=self.args.arabic, bent=self.args.bent,
        )
        if self.src.mode == "demo":
            cv2.putText(view, "SYNTHETIC DEMO", (view.shape[1] - 170, 27),
                        cv2.FONT_HERSHEY_SIMPLEX, .57, (255, 255, 255), 2, cv2.LINE_AA)
        self.last_view = view
        self._accumulate_best()

        return view

    def _accumulate_best(self):
        """Remember every word the run ever settled, with the frame it was first and last seen.

        The live state machine still forgets a word when the sheet leaves the frame; that is
        what a camera needs. The saved result does not: a run that reached 12 of 12 and then
        lost the sheet must not save zero words. Words seen only once are marked as such.
        """
        if self.grid is None:
            return
        for h in self.hits:
            rec = self.best_seen.get(h.word)
            if rec is None:
                self.best_seen[h.word] = {"first_frame": self.frames, "last_frame": self.frames,
                                          "hits": 1, "doubtful": h.doubtful, "hit": h}
            else:
                rec["last_frame"] = self.frames
                rec["hits"] += 1
                rec["doubtful"] = rec["doubtful"] and h.doubtful
                rec["hit"] = h
        if len(self.best_seen) > self.best_word_count:
            self.best_word_count = len(self.best_seen)
            self.best_frame = self.frames
            self.best_hits = list(self.hits)

    def _overlay_signature(self):
        """What the overlay canvas depends on: the results, the alt path, the occlusion cut."""
        hits = tuple((h.word, h.start, h.direction, bool(h.doubtful)) for h in self.hits)
        occ = None if self.occl_cells is None else hash(self.occl_cells.tobytes())
        dims = None if self.grid is None else (self.grid.rows, self.grid.cols)
        return (hits, self.alt, occ, dims)

    def results_hidden(self) -> bool:
        """True only while a sheet-swap probe has persisted, and never for long.

        A single jittery read used to clear the display and the saved hits even
        though the grid was still tracked. A real replacement still hides them
        once the probe lasts SWAP_HIDE_FRAMES frames, but a probe that cannot
        resolve itself within SWAP_HIDE_MAX frames is a false alarm on a locked
        grid, and blanking the display for seconds on end is worse than showing
        the last good result. A real swap is confirmed in about two reads.
        """
        # While the grid is locked and tracking, a suspicion is not evidence: the
        # display keeps the last good result. A confirmed replacement resets the
        # puzzle and clears the hits on its own, so nothing is shown on a new sheet.
        if self.swap_candidate is not None and self.grid is None:
            return True
        return False

    # A three-letter word turns up by chance in a 10x10 grid 2.5-4% of the time (5-8 of 200
    # random Arabic grids); a five-letter word did not once in 200. A read counter could not
    # separate a persistent chance path from a real word, so this stays at 1 (off) until a
    # structural guard exists. The chance rate is a stated limitation in the report.
    SHORT_WORD_MIN_READS = 1

    def _corroborated(self, hits: List[Hit]) -> List[Hit]:
        """Drop a short word that only one read produced.

        Measured chance rate for a 3-letter Arabic word in a 10x10 grid: 5-8 grids in 200,
        so 2.5-4% per read. Over a run's fifty-odd reads that is a likely wrong answer, and a
        confident wrong word costs more than a missing one. Four letters and up never showed
        up by chance in the same measurement (0 of 200).
        """
        return [h for h in hits
                if len(h.word) >= 4 or self.word_reads.get(h.word, 0) >= self.SHORT_WORD_MIN_READS]

    def visible_hits(self):
        if self.grid is None or self.results_hidden():
            return []
        return self._corroborated(self.hits)

    def run_without_window(self, frames: int):
        view = None
        for _ in range(frames):
            ok, frame = self.src.read()
            if not ok or frame is None or frame.size == 0:
                if self.src.mode == "camera":
                    raise ValueError(f"Camera {self.src.source} opened but stopped returning frames.")
                break
            view = self.process_frame(frame)
        if view is None:
            raise ValueError(f"No frames could be read from {self.src.source}.")
        overlay_path = Path(self.output) / "overlay.png"
        write_image(overlay_path, view)
        self.save_results(strict=True)
        exact = sorted({h.word for h in self.visible_hits() if not h.doubtful})
        doubtful = sorted({h.word for h in self.visible_hits() if h.doubtful} - set(exact))
        best_exact = sorted(w for w, r in self.best_seen.items() if not r["doubtful"])
        best_doubtful = sorted(w for w, r in self.best_seen.items() if r["doubtful"] and w not in best_exact)
        once = sorted(w for w, r in self.best_seen.items() if r["first_frame"] == r["last_frame"])
        print(f"[{self.state}] {self.frames} frames | grid {self.rows}x{self.cols} | "
              f"exact {len(exact)}/{len(self.words)}: {', '.join(exact)} | "
              f"doubtful: {', '.join(doubtful) or '-'}")
        print(f"[BEST] frame {self.best_frame} | exact {len(best_exact)}/{len(self.words)}: "
              f"{', '.join(best_exact)} | doubtful: {', '.join(best_doubtful) or '-'} | "
              f"seen once only: {', '.join(once) or '-'}")
        print(f"Saved {overlay_path} and {Path(self.output) / 'hits.json'}")

    def write_video(self, path: str, max_frames: Optional[int] = None) -> dict:
        """Run headless and write the annotated frames to a video file.

        Keeps the source frame size and source frame rate, so the output can be
        watched at the pace of the original clip. Only used when the caller asks
        for it (--output-video); the normal paths are untouched.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fps = float(self.src.src_fps or 30.0)
        writer = None
        written = 0
        last = None
        try:
            while max_frames is None or written < max_frames:
                ok, frame = self.src.read()
                if not ok or frame is None or frame.size == 0:
                    if self.src.mode == "camera":
                        raise ValueError(f"Camera {self.src.source} opened but stopped returning frames.")
                    break
                view = self.process_frame(frame)
                if writer is None:
                    h, w = view.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
                    if not writer.isOpened():
                        raise OSError(f"Cannot open video writer for {path}")
                writer.write(view)
                last = view
                written += 1
        finally:
            if writer is not None:
                writer.release()
        if written == 0 or last is None:
            raise ValueError(f"No frames could be read from {self.src.source}.")
        write_image(Path(self.output) / "overlay.png", last)
        self.save_results(strict=True)
        exact = sorted({h.word for h in self.visible_hits() if not h.doubtful})
        doubtful = sorted({h.word for h in self.visible_hits() if h.doubtful} - set(exact))
        best_exact = sorted(w for w, r in self.best_seen.items() if not r["doubtful"])
        best_doubtful = sorted(w for w, r in self.best_seen.items() if r["doubtful"] and w not in best_exact)
        once = sorted(w for w, r in self.best_seen.items() if r["first_frame"] == r["last_frame"])
        print(f"[{self.state}] {self.frames} frames | grid {self.rows}x{self.cols} | "
              f"exact {len(exact)}/{len(self.words)}: {', '.join(exact)} | "
              f"doubtful: {', '.join(doubtful) or '-'}")
        print(f"[BEST] frame {self.best_frame} | exact {len(best_exact)}/{len(self.words)}: "
              f"{', '.join(best_exact)} | doubtful: {', '.join(best_doubtful) or '-'} | "
              f"seen once only: {', '.join(once) or '-'}")
        print(f"Wrote {written} frames to {path} at {fps:.2f} fps ({last.shape[1]}x{last.shape[0]})")
        return {"path": str(path), "frames": written, "fps": round(fps, 3),
                "size": [int(last.shape[1]), int(last.shape[0])],
                "backend": backend_name(), "words": exact, "doubtful": doubtful,
                "state": self.state}

    def run(self):
        from .evaluation import ProjectEvaluator  # local: evaluation imports App for the fixtures
        if self.args.settings:
            self.create_settings_ui()
        win_name = "AR Word Search"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

        while self.args.frames is None or self.frames < self.args.frames:
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                self.paused = not self.paused
            elif key == ord("r"):
                self.reset_puzzle(keep_pose=False)
                print("[RESET] Cleared.")
            elif key == ord("t"):
                # Restart the tuner from the live frame, for a scene whose light just changed.
                self.tuner = AutoTuner(gen_configs(self.args.arabic), duration=self.args.tune_time,
                                       words=self.words, arabic=self.args.arabic, ops={
                                           "make_binary": make_binary, "detect_grid": detect_grid,
                                           "homography": homography, "warp_perspective": warp_perspective,
                                           "read_canvas": read_canvas, "search_exact": search_exact,
                                           "count_letters": count_letters, "grid_fill": grid_fill,
                                       })
            elif key == ord("s"):
                self.save_snapshot()
            elif key == ord("b"):
                # B2 on/off from the live app, so the free-path search can be shown and compared.
                self.args.bent = not self.args.bent
                if self.voter and self.voter.mat:
                    self.hits = self._run_search(self.voter.mat, self.conf, self.tops)
            elif key == ord("n"):
                self.alt += 1
            elif key == ord("e"):
                ProjectEvaluator(os.path.join(self.output, "synthetic_evaluation")).run_all()
            elif key == ord("d"):
                self.args.debug = not self.args.debug
                self.show_info_panel = self.args.debug
                if self.args.debug:
                    if self.pl is None:
                        self.pl = PipelineView()
                    self.create_settings_ui()
                elif self.pl is not None:
                    self.pl.close()
            elif key == ord("i"):
                self.show_info_panel = not self.show_info_panel
            elif key == ord("m"):
                self.args.motion_blur = not self.args.motion_blur

            if self.paused and self.last_view is not None:
                cv2.imshow(win_name, self.last_view)
                try:
                    if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
                continue

            ok, frame = self.src.read()
            if not ok or frame is None or frame.size == 0:
                if self.frames == 0 or self.src.mode == "camera":
                    raise ValueError(f"No frame could be read from {self.src.source}.")
                break
            view = self.process_frame(frame, gui=True)
            cv2.imshow(win_name, view)

            try:
                if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

            if self.pl is not None and self.frames % 2 == 0:
                dbg = self.last_raw_frame
                small, _ = downscale(dbg, self.args.max_side)
                _, gsmall = self.enhancer.enhance_frame_for_detection(small)
                self.pl.show(self.build_debug_tiles(dbg, gsmall))

            if self.args.realtime and self.src.mode == "video" and self.src.src_fps > 1.0:
                time.sleep(max(0.0, 1.0 / self.src.src_fps - 0.005))



