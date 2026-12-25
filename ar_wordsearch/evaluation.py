
import csv
import json
import math
import os
import time
from argparse import Namespace
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import (
    ARABIC_28, ARABIC_FAMILIES, ENGLISH_26, AUTO_WORDS_EN, AUTO_WORDS_AR, EXPECTED_HOLES,
    F_NAMES, FILTER_GAUSSIAN, PALETTE, SHADOW_SWEEP, T_NAMES, E_NAMES, M_NAMES, INP_NAMES,
    FONT_FILES_EN, FONT_FILES_AR, DIRS_EN, DIRS_AR,
)
from .utils import (to_gray, downscale, read_image, write_image, warp_perspective,
                    morphology, connected_components, ncc_scores, get_perspective_transform,
                    compute_psnr)
from .t1_pipeline import (ImageEnhancer, apply_filter, apply_threshold, apply_edges, apply_morph,
                          apply_inpainting, make_binary, add_gaussian_noise, add_motion_blur,
                          add_synthetic_shadow, compute_sharpness, normalise_light)
from .t2_grid import (Grid, detect_grid, build_grid, warp_canvas, is_valid_quad, order_corners,
                      estimate_size, count_letters, grid_fill, homography, refine_grid)
from .t3_reading import (Hit, read_canvas, search_exact, search_tolerant, disambiguate_arabic,
                         disambiguate_english, template_bank_en, template_bank_arabic)
from .b1_arabic import (get_arabic_font, put_arabic, arabic_text_width, draw_arabic_centered,
                        HAS_ARABIC, Image, ImageDraw)
from .b2_freepath import search_bent
from .t4_tracking import detect_occlusion_canvas
from .t5_overlay import Overlay, project_overlay, draw_status_bar


def generate_synthetic_puzzle(words: List[str], n: int = 12, arabic: bool = False,
                              bent: bool = False, seed: int = 42,
                              paper_bgr: Tuple[int, int, int] = (248, 248, 248),
                              cell: int = 68) -> Tuple[np.ndarray, List[List[str]], np.ndarray]:
    """Generates a printed-style Word Search paper with ground-truth matrix & grid corners."""
    grid = [[""] * n for _ in range(n)]
    rng = np.random.default_rng(seed)
    dirs = DIRS_AR if arabic else DIRS_EN

    for w in words:
        for _ in range(1500):
            if bent and len(w) >= 3:
                r, c = int(rng.integers(n)), int(rng.integers(n))
                if grid[r][c] not in ("", w[0]):
                    continue
                path = [(r, c)]
                used = {(r, c)}
                ok = True
                for ch in w[1:]:
                    nbrs = []
                    for dr, dc in dirs:
                        rr, cc = path[-1][0] + dr, path[-1][1] + dc
                        if 0 <= rr < n and 0 <= cc < n and (rr, cc) not in used:
                            if grid[rr][cc] in ("", ch):
                                nbrs.append((rr, cc))
                    if not nbrs:
                        ok = False
                        break
                    nxt = nbrs[int(rng.integers(len(nbrs)))]
                    path.append(nxt)
                    used.add(nxt)
                if ok:
                    for (rr, cc), ch in zip(path, w):
                        grid[rr][cc] = ch
                    break
            else:
                dr, dc = dirs[int(rng.integers(8))]
                r, c = int(rng.integers(n)), int(rng.integers(n))
                er, ec = r + dr * (len(w) - 1), c + dc * (len(w) - 1)
                if not (0 <= er < n and 0 <= ec < n):
                    continue
                cells = [(r + dr * i, c + dc * i) for i in range(len(w))]
                if all(grid[rr][cc] in ("", w[i]) for i, (rr, cc) in enumerate(cells)):
                    for i, (rr, cc) in enumerate(cells):
                        grid[rr][cc] = w[i]
                    break

    alphabet = ARABIC_28 if arabic else ENGLISH_26
    for r in range(n):
        for c in range(n):
            if not grid[r][c]:
                grid[r][c] = alphabet[int(rng.integers(len(alphabet)))]

    x0, y0 = 130, 210
    pw, ph = x0 * 2 + n * cell, y0 + n * cell + 230
    paper = np.full((ph, pw, 3), paper_bgr, np.uint8)

    if arabic:
        font = get_arabic_font(max(24, int(cell * 0.72)))
        rgb_bg = (paper_bgr[2], paper_bgr[1], paper_bgr[0])
        img_pil = Image.new("RGB", (pw, ph), rgb_bg)
        draw = ImageDraw.Draw(img_pil)
        fs = get_arabic_font(26)
        ft = get_arabic_font(52)
        draw.text((x0, 85), "WORD SEARCH (AR)", fill=(20, 20, 20), font=ft)
        draw.rectangle([(x0 - 10, y0 - 10), (x0 + n * cell + 10, y0 + n * cell + 10)],
                       outline=(15, 15, 15), width=6)
        for r in range(n):
            for c in range(n):
                draw_arabic_centered(draw, grid[r][c],
                                     x0 + c * cell + cell / 2.0,
                                     y0 + r * cell + cell / 2.0, font, color=(15, 15, 15))
        for i, w in enumerate(words):
            draw_arabic_centered(draw, w, x0 + (i % 4) * 200 + 80,
                                 y0 + n * cell + 65 + (i // 4) * 45, fs, color=(35, 35, 35))
        paper = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    else:
        cv2.putText(paper, "WORD SEARCH", (x0, 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.9, (20, 20, 20), 5, cv2.LINE_AA)
        cv2.rectangle(paper, (x0 - 10, y0 - 10),
                      (x0 + n * cell + 10, y0 + n * cell + 10), (15, 15, 15), 6)
        fscale = max(0.7, cell / 44.0)
        thick = max(2, int(cell / 17))
        for r in range(n):
            for c in range(n):
                ch = grid[r][c]
                (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_DUPLEX, fscale, thick)
                tx = x0 + c * cell + (cell - tw) // 2
                ty = y0 + r * cell + (cell + th) // 2
                cv2.putText(paper, ch, (tx, ty), cv2.FONT_HERSHEY_DUPLEX, fscale, (15, 15, 15), thick, cv2.LINE_AA)
        for i, w in enumerate(words):
            cv2.putText(paper, w, (x0 + (i % 4) * 200, y0 + n * cell + 75 + (i // 4) * 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (35, 35, 35), 2, cv2.LINE_AA)

    grid_corners_paper = np.float32([
        [x0 - 10, y0 - 10],
        [x0 + n * cell + 10, y0 - 10],
        [x0 + n * cell + 10, y0 + n * cell + 10],
        [x0 - 10, y0 + n * cell + 10],
    ])
    return paper, grid, grid_corners_paper


def warp_paper_to_scene(paper: np.ndarray, grid_corners_paper: np.ndarray,
                        angle_deg: float = 0.0, scale: float = 0.48,
                        tilt_deg: float = 0.0, shift_xy: Tuple[float, float] = (0.0, 0.0),
                        out_size: Tuple[int, int] = (1280, 720),
                        bg_color: Tuple[int, int, int] = (75, 105, 145)) -> Tuple[np.ndarray, np.ndarray]:
    """Renders paper onto a 1280x720 desk scene with exact rotation, distance, tilt, and shift."""
    W, H = out_size
    ph, pw = paper.shape[:2]
    src_pts = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    w, h = pw * scale, ph * scale
    rad = math.radians(angle_deg)
    # Perspective foreshortening for realistic tilt angle (degrees)
    tilt_rad = math.radians(np.clip(tilt_deg, 0.0, 72.0))
    cos_t = max(0.22, math.cos(tilt_rad))
    sin_t = math.sin(tilt_rad)
    top_shrink = 0.22 * sin_t * w
    h_proj = h * cos_t

    base = np.float32([
        [-w / 2 + top_shrink, -h_proj / 2],
        [w / 2 - top_shrink, -h_proj / 2],
        [w / 2, h_proj / 2],
        [-w / 2, h_proj / 2],
    ])
    R = np.float32([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    quad = base @ R.T + np.float32([W / 2.0 + shift_xy[0], H / 2.0 + shift_xy[1]])

    Hmat = get_perspective_transform(src_pts, quad)
    bg = np.full((H, W, 3), bg_color, np.uint8)
    wp = warp_perspective(paper, Hmat, (W, H), flags=cv2.INTER_LINEAR)
    mk = warp_perspective(np.full((ph, pw), 255, np.uint8), Hmat, (W, H)) > 0
    bg[mk] = wp[mk]
    gt_grid_quad = cv2.perspectiveTransform(grid_corners_paper.reshape(-1, 1, 2), Hmat).reshape(4, 2)
    return bg, gt_grid_quad


class ProjectEvaluator:
    """
    Executes EVERY evaluation benchmark required by the project specification (T1–T5, B1, B2)
    and exports all CSV, JSON, PNG Confusion Matrices, and 10 test Snapshots to results/.
    """

    def __init__(self, out_dir: str = "results"):
        self.out_dir = out_dir
        self.enhancer = ImageEnhancer(mode=1)
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(os.path.join(out_dir, "snapshots"), exist_ok=True)

    @staticmethod
    def _save_json(path: str, obj):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _save_csv(path: str, headers: List[str], rows: List[list]):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(headers)
            w.writerows(rows)

    @staticmethod
    def _render_confusion_png(cm: np.ndarray, labels: List[str], out_path: str, title: str):
        n = len(labels)
        cell = 26
        pad_l, pad_t = 60, 60
        img = np.full((pad_t + n * cell + 20, pad_l + n * cell + 20, 3), 245, np.uint8)
        cv2.putText(img, title, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2, cv2.LINE_AA)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        norm = cm / row_sums.astype(np.float32)

        for i in range(n):
            for j in range(n):
                v = float(norm[i, j])
                y0, x0 = pad_t + i * cell, pad_l + j * cell
                if i == j:
                    col = (int(240 - 180 * v), int(245 - 60 * v), int(240 - 180 * v))
                else:
                    col = (int(245 - 190 * v), int(245 - 190 * v), 245)
                cv2.rectangle(img, (x0, y0), (x0 + cell, y0 + cell), col, -1)
                cv2.rectangle(img, (x0, y0), (x0 + cell, y0 + cell), (210, 210, 210), 1)
                if cm[i, j] > 0:
                    cv2.putText(img, str(int(cm[i, j])), (x0 + 4, y0 + cell - 7),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (15, 15, 15), 1, cv2.LINE_AA)
            lbl = labels[i] if labels[i].isascii() else str(i + 1)
            cv2.putText(img, lbl, (12, pad_t + i * cell + cell - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
            cv2.putText(img, lbl, (pad_l + i * cell + 6, pad_t - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
        write_image(out_path, img)

    def _eval_t1_filters_thresholds(self) -> dict:
        paper, gt, gpts = generate_synthetic_puzzle(AUTO_WORDS_EN, n=10, arabic=False, seed=101, cell=64)
        scene, gt_quad = warp_paper_to_scene(paper, gpts, angle_deg=6.0, scale=0.52, tilt_deg=8.0)
        clean_gray = to_gray(scene)
        noisy_blur = add_motion_blur(add_gaussian_noise(clean_gray, sigma=16.0), k=5)

        H_gt, _ = homography(gt_quad, 10 * 80, 10 * 80)
        # The brief names three filters. None is kept as the baseline row: it is the row that
        # shows whether a filter earns its place against no filtering at all.
        brief_filters = [F_NAMES.index(n) for n in ("None", "Gaussian", "Median", "Bilateral")]
        filter_rows = []
        for fi in brief_filters:
            fname = F_NAMES[fi]
            t0 = time.perf_counter()
            out = apply_filter(noisy_blur, fi)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            psnr = compute_psnr(clean_gray, out)
            cg = warp_perspective(out, H_gt, (10 * 80, 10 * 80))
            mat, _, _ = read_canvas(cg, 10, 10, 80, arabic=False)
            acc = sum(mat[r][c] == gt[r][c] for r in range(10) for c in range(10)) / 100.0
            filter_rows.append(["Filter", fname, round(psnr, 2), round(dt_ms, 2), round(acc * 100.0, 2), "Noise+Blur"])

        # Otsu against Adaptive on uneven lighting, measured where the choice is actually made:
        # the threshold is applied to the whole warped canvas, then the cells are segmented on
        # that binary. (The per-cell step forces Otsu for both modes, so a per-cell comparison
        # would score the same code path twice and say nothing.)
        canvas_gray = to_gray(warp_perspective(scene, H_gt, (800, 800)))
        sweep_rows = []
        break_point = {}
        for strength in SHADOW_SWEEP:
            shadowed = add_synthetic_shadow(canvas_gray, strength=strength)
            for ti, tname in enumerate(T_NAMES):
                t0 = time.perf_counter()
                b = apply_threshold(shadowed, ti)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                mat, _, _ = read_canvas(255 - b, 10, 10, 80, arabic=False)
                correct = sum(mat[r][c] == gt[r][c] for r in range(10) for c in range(10))
                acc = correct / 100.0
                sweep_rows.append(["Canvas", tname, round(float(strength), 2), round(dt_ms, 2),
                                   round(acc * 100.0, 2), "UnevenShadow"])
                if tname not in break_point and acc < 0.90:
                    break_point[tname] = round(float(strength), 2)
        # The headline pair is taken at the strongest shadow both methods were asked to survive.
        probe_strength = SHADOW_SWEEP[-2]
        thresh_rows = []
        for row in sweep_rows:
            if abs(float(row[2]) - probe_strength) < 1e-9:
                thresh_rows.append(["Threshold", row[1], 1, row[3], row[4],
                                    "UnevenShadow strength %.2f" % probe_strength])

        self._save_csv(
            os.path.join(self.out_dir, "threshold_shadow_sweep.csv"),
            ["Category", "Method", "Shadow_strength", "Time_ms", "Char_Accuracy_pct", "Condition"],
            sweep_rows,
        )
        self._save_json(os.path.join(self.out_dir, "threshold_shadow_sweep.json"),
                        {"strengths": list(SHADOW_SWEEP), "rows": sweep_rows,
                         "fails_below_90pct_at": break_point,
                         "headline_strength": probe_strength})

        all_rows = filter_rows + thresh_rows
        self._save_csv(
            os.path.join(self.out_dir, "filter_threshold_comparison.csv"),
            ["Category", "Method", "PSNR_or_Detected", "Time_ms", "Char_Accuracy_pct", "Condition"],
            all_rows,
        )
        res = {"filters": filter_rows, "thresholds": thresh_rows}
        self._save_json(os.path.join(self.out_dir, "filter_threshold_comparison.json"), res)
        return res

    def _eval_t2_grid_and_rejection(self) -> dict:
        pos_cases, neg_cases = [], []
        for sz in (8, 12, 16):
            paper, _, gpts = generate_synthetic_puzzle(AUTO_WORDS_EN[:6], n=sz, seed=sz * 7, cell=56)
            scene, gt_q = warp_paper_to_scene(paper, gpts, angle_deg=12.0, scale=0.48, tilt_deg=15.0)
            small, sc = downscale(scene, 640)
            _, gsmall = self.enhancer.enhance_frame_for_detection(small)
            b = apply_threshold(apply_filter(gsmall, FILTER_GAUSSIAN), 1)
            det = detect_grid(b, gsmall)
            ok = det is not None
            r_est, c_est = (det[1], det[2]) if ok else (0, 0)
            err = 0.0
            if ok:
                base = det[0] / sc
                ref = refine_grid(scene, base, self.enhancer)
                if ref is not None:
                    base, r_est, c_est = ref
                err = float(np.mean(np.linalg.norm(order_corners(base) - order_corners(gt_q), axis=1)))
            pos_cases.append({"gt_size": f"{sz}x{sz}", "detected": ok, "est_size": f"{r_est}x{c_est}", "corner_err_px": round(err, 2)})

        # Negative frames (must return None / rejected)
        blank = np.full((720, 1280, 3), 230, np.uint8)
        noisy = add_gaussian_noise(np.full((720, 1280, 3), 120, np.uint8), sigma=35.0)
        text_page = np.full((720, 1280, 3), 245, np.uint8)
        cv2.rectangle(text_page, (180, 80), (1100, 640), (20, 20, 20), 3)
        for ln in range(14):
            cv2.putText(text_page, "This is an ordinary paragraph of text without any letter grid.",
                        (210, 130 + ln * 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (25, 25, 25), 2)

        for name, img in (("blank_surface", blank), ("random_noise", noisy), ("plain_text_page", text_page)):
            small, _ = downscale(img, 640)
            _, gsmall = self.enhancer.enhance_frame_for_detection(small)
            b = apply_threshold(apply_filter(gsmall, FILTER_GAUSSIAN), 1)
            rejected = detect_grid(b, gsmall) is None
            neg_cases.append({"scene": name, "correctly_rejected": rejected})

        res = {"positive_grids": pos_cases, "negative_rejections": neg_cases}
        self._save_json(os.path.join(self.out_dir, "grid_rejection_test.json"), res)
        return res

    def _eval_t3_confusion_and_search(self) -> dict:
        # Build a stress-tested alphabet benchmark across fonts + noise + slight blur
        cm_with = np.zeros((26, 26), dtype=np.int32)
        cm_no = np.zeros((26, 26), dtype=np.int32)
        errors = []
        idx_map = {ch: i for i, ch in enumerate(ENGLISH_26)}

        # Construct a 13x12 grid containing every letter A-Z multiple times
        cell = 64
        for trial, (font, noise_s, blur_k) in enumerate([
            (cv2.FONT_HERSHEY_SIMPLEX, 8.0, 1),
            (cv2.FONT_HERSHEY_DUPLEX, 14.0, 3),
            (cv2.FONT_HERSHEY_COMPLEX, 12.0, 3),
            (cv2.FONT_HERSHEY_TRIPLEX, 16.0, 3),
        ]):
            canvas = np.full((2 * cell, 13 * cell), 245, np.uint8)
            gt_mat = [[""] * 13 for _ in range(2)]
            for k, ch in enumerate(ENGLISH_26):
                r, c = divmod(k, 13)
                gt_mat[r][c] = ch
                (tw, th), _ = cv2.getTextSize(ch, font, 1.45, 3)
                cv2.putText(canvas, ch, (c * cell + (cell - tw) // 2, r * cell + (cell + th) // 2),
                            font, 1.45, 18, 3, cv2.LINE_AA)
            degraded = add_gaussian_noise(canvas, sigma=noise_s, seed=trial + 10)
            if blur_k >= 3:
                degraded = add_motion_blur(degraded, k=blur_k, angle_deg=trial * 20.0)

            mat_w, conf_w, tops_w = read_canvas(degraded, 2, 13, cell, arabic=False, use_secondary_features=True)
            mat_n, _, _ = read_canvas(degraded, 2, 13, cell, arabic=False, use_secondary_features=False)
            for r in range(2):
                for c in range(13):
                    gt_ch = gt_mat[r][c]
                    gi = idx_map[gt_ch]
                    pw = mat_w[r][c]
                    pn = mat_n[r][c]
                    if pw in idx_map:
                        cm_with[gi, idx_map[pw]] += 1
                    if pn in idx_map:
                        cm_no[gi, idx_map[pn]] += 1
                    if pw != gt_ch:
                        errors.append({
                            "trial": trial, "true": gt_ch, "predicted": pw,
                            "conf": round(conf_w[r][c], 3),
                            "top3": [(x, round(s, 3)) for x, s in tops_w[r][c][:3]],
                        })

        acc_with = float(np.trace(cm_with)) / (4 * 26) * 100.0
        acc_no = float(np.trace(cm_no)) / (4 * 26) * 100.0

        self._save_csv(
            os.path.join(self.out_dir, "confusion_matrix_en.csv"),
            ["True\\Pred"] + list(ENGLISH_26),
            [[ENGLISH_26[i]] + cm_with[i].tolist() for i in range(26)],
        )
        self._save_json(os.path.join(self.out_dir, "confusion_matrix_en.json"), {
            "labels": list(ENGLISH_26),
            "accuracy_with_features_pct": round(acc_with, 2),
            "accuracy_template_only_pct": round(acc_no, 2),
            "matrix": cm_with.tolist(),
            "unread_with_features": 4 * 26 - int(cm_with.sum()),
            "unread_without_features": 4 * 26 - int(cm_no.sum()),
        })
        self._render_confusion_png(
            cm_with, list(ENGLISH_26),
            os.path.join(self.out_dir, "confusion_matrix_en.png"),
            f"English Confusion Matrix (Acc={acc_with:.1f}% vs Raw={acc_no:.1f}%)",
        )

        # Pair confusion counts
        pair_counts = Counter()
        for i in range(26):
            for j in range(26):
                if i != j and cm_with[i, j] > 0:
                    pair_counts[f"{ENGLISH_26[i]}->{ENGLISH_26[j]}"] += int(cm_with[i, j])
        err_report = {
            "accuracy_with_secondary_features_pct": round(acc_with, 2),
            "accuracy_without_secondary_features_pct": round(acc_no, 2),
            "top_confused_pairs": pair_counts.most_common(10),
            "sample_errors": errors[:15],
        }
        self._save_json(os.path.join(self.out_dir, "error_analysis.json"), err_report)
        self._save_csv(
            os.path.join(self.out_dir, "error_analysis.csv"),
            ["Trial", "True", "Predicted", "Confidence", "Top3"],
            [[e["trial"], e["true"], e["predicted"], e["conf"], str(e["top3"])] for e in errors[:20]],
        )

        # Search Engine test (8 directions, repeated, intersecting, palindrome, missing, tolerant)
        test_words = ["CAMERA", "RADAR", "PIXEL", "EDGE", "NOTHERE"]
        paper, gt, gpts = generate_synthetic_puzzle(["CAMERA", "RADAR", "PIXEL", "EDGE"], n=10, seed=55)
        ex = search_exact(gt, test_words)
        # Inject one low-confidence corruption in CAMERA to verify Tolerant Search recovery & 0 FP on NOTHERE
        corrupted = [row[:] for row in gt]
        conf_sim = [[0.95] * 10 for _ in range(10)]
        tops_sim = [[[(gt[r][c], 0.95)] for c in range(10)] for r in range(10)]
        cam_hit = next((h for h in ex if h.word == "CAMERA"), None)
        if cam_hit is not None:
            rr, cc = cam_hit.cells[2]
            orig = corrupted[rr][cc]
            corrupted[rr][cc] = "X"
            conf_sim[rr][cc] = 0.58
            tops_sim[rr][cc] = [("X", 0.58), (orig, 0.54), ("Z", 0.40)]
        ex_c = search_exact(corrupted, test_words)
        tol_c = search_tolerant(corrupted, conf_sim, tops_sim, [w for w in test_words if w not in {h.word for h in ex_c}])
        search_res = {
            "exact_found_clean": sorted({h.word for h in ex}),
            "palindrome_radar_unique_hits": sum(1 for h in ex if h.word == "RADAR"),
            "tolerant_recovered_camera": any(h.word == "CAMERA" and h.doubtful for h in tol_c),
            "false_positive_on_absent_word": any(h.word == "NOTHERE" for h in (ex_c + tol_c)),
        }
        self._save_json(os.path.join(self.out_dir, "search_engine_test.json"), search_res)
        return {"acc_with_pct": round(acc_with, 2), "acc_no_pct": round(acc_no, 2), "search": search_res}

    def _eval_t4_robustness(self) -> dict:
        paper, gt, gpts = generate_synthetic_puzzle(AUTO_WORDS_EN, n=10, seed=77, cell=64)

        # 1) Minimum readable cell size sweep
        cell_rows = []
        min_good_cell = None
        for cpx in (48, 36, 28, 22, 18, 14, 12):
            H_sz, _ = homography(gpts, 10 * cpx, 10 * cpx)
            w_small = warp_perspective(paper, H_sz, (10 * cpx, 10 * cpx), flags=cv2.INTER_AREA)
            w_up = cv2.resize(w_small, (10 * 80, 10 * 80), interpolation=cv2.INTER_CUBIC)
            cg = self.enhancer.enhance_warped_canvas(w_up, float(cpx))
            mat, _, _ = read_canvas(cg, 10, 10, 80, arabic=False)
            acc = sum(mat[r][c] == gt[r][c] for r in range(10) for c in range(10)) / 100.0 * 100.0
            cell_rows.append([cpx, round(acc, 2)])
            if acc >= 85.0:
                min_good_cell = cpx
        self._save_csv(os.path.join(self.out_dir, "robustness_cell_size.csv"),
                       ["Cell_Size_px", "Char_Accuracy_pct"], cell_rows)

        # 2) Maximum tilt angle sweep
        tilt_rows = []
        max_good_tilt = 0
        for deg in (0, 15, 25, 35, 45, 55, 65):
            scene, gt_q = warp_paper_to_scene(paper, gpts, angle_deg=5.0, scale=0.50, tilt_deg=float(deg))
            small, sc = downscale(scene, 640)
            _, gsmall = self.enhancer.enhance_frame_for_detection(small)
            det = detect_grid(apply_threshold(apply_filter(gsmall, FILTER_GAUSSIAN), 1), gsmall)
            if det is None:
                tilt_rows.append([deg, 0, -1.0, 0.0])
                continue
            base = det[0] / sc
            err = float(np.mean(np.linalg.norm(order_corners(base) - order_corners(gt_q), axis=1)))
            g = build_grid(base, 10, 10, 80, 0)
            cg = self.enhancer.enhance_warped_canvas(warp_perspective(scene, g.H, g.size, flags=cv2.INTER_CUBIC), g.approx_source_cell_px())
            mat, _, _ = read_canvas(cg, 10, 10, 80, arabic=False)
            acc = sum(mat[r][c] == gt[r][c] for r in range(10) for c in range(10)) / 100.0 * 100.0
            tilt_rows.append([deg, 1, round(err, 2), round(acc, 2)])
            if acc >= 80.0:
                max_good_tilt = deg
        self._save_csv(os.path.join(self.out_dir, "robustness_tilt.csv"),
                       ["Tilt_Deg", "Detected", "Corner_Reproj_px", "Char_Accuracy_pct"], tilt_rows)

        # 3) Occlusion (up to 25%) + Uneven Lighting + Color Paper
        occl_rows = []
        base_scene, gt_q = warp_paper_to_scene(paper, gpts, angle_deg=8.0, scale=0.50, tilt_deg=10.0)
        g_ref = build_grid(gt_q, 10, 10, 80, 0)
        ref_warp = warp_canvas(base_scene, g_ref)
        for pct in (0, 10, 20, 25):
            test_warp = ref_warp.copy()
            gt_mask = np.zeros(test_warp.shape[:2], np.uint8)
            if pct > 0:
                w_cov = int(test_warp.shape[1] * (pct / 100.0))
                # Draw synthetic skin-colored hand rectangle on right side
                cv2.rectangle(test_warp, (test_warp.shape[1] - w_cov, 100),
                              (test_warp.shape[1], test_warp.shape[0] - 100), (140, 170, 225), -1)
                cv2.rectangle(gt_mask, (test_warp.shape[1] - w_cov, 100),
                              (test_warp.shape[1], test_warp.shape[0] - 100), 255, -1)
            occl_px, occl_c = detect_occlusion_canvas(test_warp, ref_warp, g_ref)
            inter = int(np.logical_and(occl_px > 0, gt_mask > 0).sum())
            union = int(np.logical_or(occl_px > 0, gt_mask > 0).sum())
            iou = 1.0 if (pct == 0 and union == 0) else (inter / float(max(union, 1)))
            occl_rows.append([f"Occlusion_{pct}pct", round(float(occl_c.mean()) * 100.0, 1), round(iou, 3)])

        # Warm colored paper test (yellowish paper cast)
        warm_paper, gt_w, gpts_w = generate_synthetic_puzzle(AUTO_WORDS_EN, n=10, seed=88, paper_bgr=(185, 228, 248))
        warm_scene, gq_w = warp_paper_to_scene(warm_paper, gpts_w, angle_deg=-7.0, scale=0.50)
        warm_scene = add_synthetic_shadow(warm_scene, strength=0.45)
        gw = build_grid(gq_w, 10, 10, 80, 0)
        cg_w = self.enhancer.enhance_warped_canvas(warp_canvas(warm_scene, gw), gw.approx_source_cell_px())
        mat_w, _, _ = read_canvas(cg_w, 10, 10, 80, arabic=False)
        warm_acc = sum(mat_w[r][c] == gt_w[r][c] for r in range(10) for c in range(10)) / 100.0 * 100.0
        occl_rows.append(["WarmPaper+Shadow_CharAcc_pct", round(warm_acc, 2), 1.0])

        self._save_csv(os.path.join(self.out_dir, "robustness_occlusion_lighting.csv"),
                       ["Scenario", "Metric_Value", "IoU_or_Status"], occl_rows)
        return {"min_cell_px": min_good_cell, "max_tilt_deg": max_good_tilt, "warm_shadow_acc_pct": round(warm_acc, 2)}

    def _eval_b1_arabic(self) -> dict:
        if not HAS_ARABIC:
            res = {"available": False, "note": "Install Pillow, arabic-reshaper, python-bidi for B1 Arabic."}
            self._save_json(os.path.join(self.out_dir, "confusion_matrix_ar.json"), res)
            return res

        cm_ar = np.zeros((28, 28), dtype=np.int32)
        idx_map = {ch: i for i, ch in enumerate(ARABIC_28)}
        dot_rows = []

        for cpx in (56, 40, 28, 20, 14):
            img_pil = Image.new("L", (7 * cpx, 4 * cpx), 248)
            draw = ImageDraw.Draw(img_pil)
            font = get_arabic_font(max(12, int(cpx * 0.72)))
            gt_m = [[""] * 7 for _ in range(4)]
            for k, ch in enumerate(ARABIC_28):
                r, c = divmod(k, 7)
                gt_m[r][c] = ch
                draw_arabic_centered(draw, ch, c * cpx + cpx / 2.0, r * cpx + cpx / 2.0, font, color=15)
            arr = np.array(img_pil)
            up = cv2.resize(arr, (7 * 80, 4 * 80), interpolation=cv2.INTER_CUBIC)
            mat, _, _ = read_canvas(up, 4, 7, 80, arabic=True)
            correct = 0
            dot_errors = 0
            for r in range(4):
                for c in range(7):
                    gt_ch, pred_ch = gt_m[r][c], mat[r][c]
                    if cpx >= 28 and pred_ch in idx_map:
                        cm_ar[idx_map[gt_ch], idx_map[pred_ch]] += 1
                    if pred_ch == gt_ch:
                        correct += 1
                    elif ARABIC_FAMILIES.get(gt_ch, "X") == ARABIC_FAMILIES.get(pred_ch, "Y"):
                        dot_errors += 1
            dot_rows.append([cpx, round(correct / 28.0 * 100.0, 2), dot_errors])

        acc_ar = float(np.trace(cm_ar)) / (3 * 28) * 100.0
        self._save_csv(
            os.path.join(self.out_dir, "confusion_matrix_ar.csv"),
            ["True\\Pred"] + list(ARABIC_28),
            [[ARABIC_28[i]] + cm_ar[i].tolist() for i in range(28)],
        )
        self._save_json(os.path.join(self.out_dir, "confusion_matrix_ar.json"), {
            "available": True, "labels": list(ARABIC_28),
            "accuracy_pct": round(acc_ar, 2), "matrix": cm_ar.tolist(),
            "unread": 3 * 28 - int(cm_ar.sum()),
        })
        self._render_confusion_png(
            cm_ar, list(ARABIC_28),
            os.path.join(self.out_dir, "confusion_matrix_ar.png"),
            f"Arabic 28-Letter Confusion Matrix (Acc={acc_ar:.1f}%)",
        )
        self._save_csv(
            os.path.join(self.out_dir, "arabic_dot_analysis.csv"),
            ["Cell_Size_px", "Arabic_Accuracy_pct", "Same_Family_Dot_Errors"],
            dot_rows,
        )
        return {"available": True, "arabic_acc_pct": round(acc_ar, 2), "dot_sweep": dot_rows}

    def _eval_b2_bent(self) -> dict:
        words10 = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "EDGE", "BLUR", "MATCH", "VISION", "WARP"]
        _, gt16, _ = generate_synthetic_puzzle(words10, n=16, arabic=False, bent=True, seed=99)
        t0 = time.perf_counter()
        hits = search_bent(gt16, words10)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        found_words = sorted({h.word for h in hits})
        res = {
            "grid_size": "16x16",
            "num_words": len(words10),
            "search_time_ms": round(dt_ms, 3),
            "reference_frame_fps": 30,
            "within_reference_frame": dt_ms < (1000 / 30),
            "words_found_count": len(found_words),
            "total_paths_found": len(hits),
            "found_words": found_words,
        }
        self._save_json(os.path.join(self.out_dir, "bent_benchmark.json"), res)
        return res

    def _generate_10_snapshots(self) -> int:
        paper, truth, gpts = generate_synthetic_puzzle(AUTO_WORDS_EN, n=12, seed=42)
        word_colors = {w: PALETTE[i % len(PALETTE)] for i, w in enumerate(AUTO_WORDS_EN)}
        scenarios = [
            ("01_clean_front", 0.0, 0.50, 0.0, False, False),
            ("02_rot_15deg", 15.0, 0.48, 5.0, False, False),
            ("03_rot_neg25deg", -25.0, 0.46, 10.0, False, False),
            ("04_distant", 8.0, 0.34, 8.0, False, False),
            ("05_close", -5.0, 0.58, 5.0, False, False),
            ("06_tilt_30deg", 6.0, 0.48, 30.0, False, False),
            ("07_uneven_shadow", 10.0, 0.48, 10.0, True, False),
            ("08_motion_blur", 4.0, 0.50, 5.0, False, True),
            ("09_shadow_and_rot", -18.0, 0.46, 18.0, True, False),
            ("10_far_tilt", 12.0, 0.36, 22.0, True, False),
        ]
        csv_rows = []
        for tag, ang, sc, tilt, shadow, mblur in scenarios:
            frame, gt_q = warp_paper_to_scene(paper, gpts, angle_deg=ang, scale=sc, tilt_deg=tilt)
            if shadow:
                frame = add_synthetic_shadow(frame, strength=0.50)
            if mblur:
                frame = add_motion_blur(frame, k=5)
            small, dsc = downscale(frame, 640)
            _, gsmall = self.enhancer.enhance_frame_for_detection(small)
            det = detect_grid(apply_threshold(apply_filter(gsmall, FILTER_GAUSSIAN), 1), gsmall)
            hits, err, dims, acc = [], None, "0x0", 0.0
            ar_view = frame.copy()
            if det is not None:
                base = det[0] / dsc
                ref = refine_grid(frame, base, self.enhancer)
                r, c = det[1], det[2]
                if ref is not None:
                    base, r, c = ref
                dims = f"{r}x{c}"
                err = float(np.mean(np.linalg.norm(order_corners(base) - order_corners(gt_q), axis=1)))
                g = build_grid(base, r, c, 80, 0)
                cg = self.enhancer.enhance_warped_canvas(warp_canvas(frame, g), g.approx_source_cell_px())
                mat, conf, tops = read_canvas(cg, r, c, 80, arabic=False)
                if (r, c) == (12, 12):
                    acc = sum(mat[y][x] == truth[y][x] for y in range(r) for x in range(c)) / 144.0
                ex = search_exact(mat, AUTO_WORDS_EN)
                rem = [w for w in AUTO_WORDS_EN if w not in {h.word for h in ex}]
                hits = ex + search_tolerant(mat, conf, tops, rem)
                ov = Overlay(g, word_colors)
                dst = np.array([[0, 0], [g.size[0], 0], g.size, [0, g.size[1]]], np.float32)
                Hs2f = get_perspective_transform(dst, g.corners)
                ar_view = project_overlay(ar_view, ov.build(hits, None, 0), Hs2f)
            ar_view = draw_status_bar(ar_view, AUTO_WORDS_EN, word_colors, hits,
                                      "SYNTHETIC", 0.0, 0.0, err or 0.0, "static sample; no live timing")
            write_image(os.path.join(self.out_dir, "snapshots", f"eval_{tag}_raw.png"), frame)
            write_image(os.path.join(self.out_dir, "snapshots", f"eval_{tag}_ar.png"), ar_view)
            csv_rows.append([tag, dims, round(100 * acc, 2), len({h.word for h in hits}), len(AUTO_WORDS_EN), round(err, 2) if err is not None else None])
        self._save_csv(os.path.join(self.out_dir, "snapshots_accuracy.csv"),
                       ["Synthetic_Snapshot", "Est_Grid", "Char_Accuracy_pct", "Words_Found", "Total_Words", "Corner_Reproj_px"], csv_rows)
        return len(scenarios)

    # Transcribed from the printed EXPERT sheet itself, cell by cell, and cross-checked
    # against the consensus read of the same sheet in results/real_captures.
    REAL_SHEET = ["CHEPSOUPINQIIE", "SSLPOYCNEILVSO", "TYUOTYXPMEUSDF", "EHXREVLISONIOL",
                  "JPHEPYLSESFLCS", "FETLNUOCHVCOLY", "DVNIRNIORYOIDE", "UNDLKRAEJKEOQL",
                  "OVRJNSSQHAGNFL", "AOJCELDWYVUIAA", "TESZIYRARBILQV", "ECILOPTENNISOL",
                  "IHANILGLIPLNEN", "EFOSANDFIGPHHX"]
    REAL_WORDS = ["LIBRARY", "SILVER", "LESSON", "POLICE", "VALLEY", "TENNIS",
                  "HYENA", "SAND", "SOUP", "RICE", "COOK", "FIG"]

    def _eval_t1_real_snapshots(self) -> dict:
        from .app import App  # local: the app imports this module for --evaluate
        """T1 Live Testing on photographs of a printed sheet, not on synthetic fixtures.

        Each photograph goes through the shipped pipeline (App, state machine, frame voter)
        for the same 14 passes the project's manifest grader uses, at the settings
        run_real_captures.py uses, so this table and the older word-count table measure the
        same protocol. Character accuracy is scored from the voter's settled matrix against
        the transcription of the printed sheet. A photograph has no ground-truth quad, so
        corner error is reported as not measurable instead of as a meaningless number.
        """
        folder = Path("examples/real-captures")
        files = sorted(folder.glob("*.jpg")) if folder.exists() else []
        truth = [list(r) for r in self.REAL_SHEET]
        rows = []
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                rows.append([f.name, "unreadable", 0.0, 0, len(self.REAL_WORDS), None, "file could not be decoded"])
                continue
            args = Namespace(source=str(f), arabic=False, bent=False, mirror=False, loop=False, enhance=1, hold=1.0,
                             pipeline=False, debug=False, motion_blur=False, max_side=800, cell=72,
                             blur_thr=0.0, no_tolerant=False, output=str(Path(self.out_dir) / "real_snapshot_work"))
            app = App(args, self.REAL_WORDS)
            try:
                for _ in range(14):
                    app.process_frame(img)
                dims, acc, note = "0x0", 0.0, "grid not found"
                if app.grid is not None:
                    dims = "%dx%d" % (app.grid.rows, app.grid.cols)
                    mat = app.voter.mat if app.voter is not None else None
                    if (app.grid.rows, app.grid.cols) == (14, 14) and mat is not None:
                        acc = sum(mat[y][x] == truth[y][x] for y in range(14) for x in range(14)) / 196.0
                        note = ""
                    else:
                        note = "grid shape is not the printed 14x14, so character accuracy is not scored"
                found = len({h.word for h in app.hits})
            finally:
                app.src.release()
            rows.append([f.name, dims, round(100.0 * acc, 2), found, len(self.REAL_WORDS), None, note])
        self._save_csv(
            os.path.join(self.out_dir, "real_snapshots_accuracy.csv"),
            ["Real_Capture", "Est_Grid", "Char_Accuracy_pct", "Words_Found", "Total_Words",
             "Corner_Reproj_px", "Note"],
            rows,
        )
        res = {"data_origin": "photographs of a printed sheet, camera evidence",
               "protocol": "14 passes through the shipped App per photograph, voter matrix scored against the printed sheet",
               "sheet": "EXPERT 14x14", "rows": rows}
        self._save_json(os.path.join(self.out_dir, "real_snapshots_accuracy.json"), res)
        return res

    # ------------------------------------------------------------------ lighting ablation
    # Real-capture lighting evidence. Two questions, both answered on the material already
    # recorded rather than on synthetic fixtures:
    #   1. What does the enhancer actually buy? Same captures, --enhance 0 / 1 / 2.
    #   2. How does the pipeline behave under the lighting conditions we actually hold?
    # The red clip is listed as a failure with its cause, not as a lighting result.
    LIGHT_CLIPS = [
        ("desk",      "video-f1fa97f2.mp4", "normal", "words_video.txt"),
        ("reference", "video-61c73c17.mp4", "normal", None),
        ("expert",    "video-5df40fa0.mp4", "normal", None),
        ("expert-dim", "video-2362c545.mp4", "dim",   None),
        ("hard",      "video-a563dbc1.mp4", "dim",    None),
        ("hard-12",   "video-6655741c.mp4", "dim",    None),
        ("red",       "video-732fe9ef.mp4", "red",    None),
    ]
    LIGHT_FRAMES = 150

    def _lighting_app(self, source: str, words: List[str], enhance: int):
        from .app import App
        args = Namespace(source=source, arabic=False, bent=False, mirror=False, loop=False,
                         enhance=enhance, hold=1.0, pipeline=False, debug=False, motion_blur=False,
                         max_side=640, cell=56, blur_thr=0.0, no_tolerant=False,
                         output=str(Path(self.out_dir) / "lighting_work"))
        return App(args, words)

    def _lighting_photos(self, enhance: int) -> List[list]:
        from .app import App
        folder = Path("examples/real-captures")
        truth = [list(r) for r in self.REAL_SHEET]
        rows = []
        for f in sorted(folder.glob("*.jpg")):
            img = cv2.imread(str(f))
            if img is None:
                rows.append([f.name, enhance, "unreadable", 0.0, 0, len(self.REAL_WORDS), "file could not be decoded"])
                continue
            args = Namespace(source=str(f), arabic=False, bent=False, mirror=False, loop=False,
                             enhance=enhance, hold=1.0, pipeline=False, debug=False, motion_blur=False,
                             max_side=800, cell=72, blur_thr=0.0, no_tolerant=False,
                             output=str(Path(self.out_dir) / "lighting_work"))
            app = App(args, self.REAL_WORDS)
            try:
                for _ in range(14):
                    app.process_frame(img)
                dims, acc, note = "0x0", 0.0, "grid not found"
                if app.grid is not None:
                    dims = "%dx%d" % (app.grid.rows, app.grid.cols)
                    mat = app.voter.mat if app.voter is not None else None
                    if (app.grid.rows, app.grid.cols) == (14, 14) and mat is not None:
                        acc = sum(mat[y][x] == truth[y][x] for y in range(14) for x in range(14)) / 196.0
                        note = ""
                    else:
                        note = "grid shape is not the printed 14x14, so character accuracy is not scored"
                found = len({h.word for h in app.hits})
            finally:
                app.src.release()
            rows.append([f.name, enhance, dims, round(100.0 * acc, 2), found, len(self.REAL_WORDS), note])
        return rows

    def _lighting_clip(self, label: str, filename: str, group: str, word_file, enhance: int) -> dict:
        path = str(Path("..").resolve() / ".." / "downloads" / filename)
        if not Path("/downloads/%s" % filename).exists():
            return {"clip": label, "group": group, "enhance": enhance, "frames": 0,
                    "lock_pct": None, "read_pct": None, "words": None, "total": None,
                    "note": "clip not present in /downloads on this machine"}
        path = "/downloads/%s" % filename
        words = []
        if word_file:
            wf = Path(word_file)
            if wf.exists():
                words = [w.strip().upper() for w in wf.read_text(encoding="utf-8").split() if w.strip()]
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        stride = max(1, total // self.LIGHT_FRAMES) if total else 1
        app = self._lighting_app(path, words or self.REAL_WORDS, enhance)
        frames = locked = read = 0
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                app.process_frame(frame)
                frames += 1
                if app.grid is not None:
                    locked += 1
                if app.voter is not None and getattr(app.voter, "mat", None) is not None:
                    read += 1
            idx += 1
        cap.release()
        try:
            app.src.release()
        except Exception:
            pass
        found = len({h.word for h in app.hits})
        return {"clip": label, "group": group, "enhance": enhance, "frames": frames,
                "lock_pct": round(100.0 * locked / frames, 2) if frames else None,
                "read_pct": round(100.0 * read / frames, 2) if frames else None,
                "words": found if words else None,
                "total": len(words) if words else None,
                "note": "" if frames else "no frames decoded"}

    def eval_lighting_ablation(self, part: str = "all") -> dict:
        """Enhancer ablation and lighting groups on real captures. Writes lighting_ablation.*"""
        out = {"data_origin": "real captures: 14 photographs of the printed 14x14 sheet and 7 recorded clips",
               "protocol": "same shipped App path for every row; enhancer mode is the only variable",
               "enhance_modes": {"0": "off", "1": "auto (default)", "2": "strong"},
               "photos": [], "clips": [], "groups": []}
        if part in ("all", "photos"):
            for enhance in (0, 1, 2):
                out["photos"].extend(self._lighting_photos(enhance))
            self._save_csv(os.path.join(self.out_dir, "lighting_photos.csv"),
                           ["Real_Capture", "Enhance", "Est_Grid", "Char_Accuracy_pct",
                            "Words_Found", "Total_Words", "Note"], out["photos"])
        if part in ("all", "clips"):
            for label, filename, group, word_file in self.LIGHT_CLIPS:
                for enhance in (0, 1):
                    out["clips"].append(self._lighting_clip(label, filename, group, word_file, enhance))
            self._save_csv(os.path.join(self.out_dir, "lighting_clips.csv"),
                           ["Clip", "Group", "Enhance", "Frames", "Lock_pct", "Read_pct",
                            "Words_Found", "Total_Words", "Note"],
                           [[r["clip"], r["group"], r["enhance"], r["frames"], r["lock_pct"],
                             r["read_pct"], r["words"], r["total"], r["note"]] for r in out["clips"]])
        if part == "all":
            for group in ("normal", "dim", "red"):
                for enhance in (0, 1):
                    rows = [r for r in out["clips"] if r["group"] == group and r["enhance"] == enhance and r["frames"]]
                    if not rows:
                        continue
                    out["groups"].append({
                        "group": group, "enhance": enhance, "clips": len(rows),
                        "lock_pct_mean": round(sum(r["lock_pct"] for r in rows) / len(rows), 2),
                        "read_pct_mean": round(sum(r["read_pct"] for r in rows) / len(rows), 2),
                        "note": "one clip only, not a trend" if len(rows) == 1 else ""})
            self._save_json(os.path.join(self.out_dir, "lighting_ablation.json"), out)
        return out


    def run_all(self) -> dict:
        print("[EVAL] Starting full project evaluation suite (T1–T5 + B1 + B2)...")
        t_start = time.perf_counter()
        summary = {
            "data_origin": "synthetic fixtures only, not physical camera evidence",
            "t1_filters_thresholds": self._eval_t1_filters_thresholds(),
            "t2_grid_and_rejection": self._eval_t2_grid_and_rejection(),
            "t3_confusion_and_search": self._eval_t3_confusion_and_search(),
            "t4_robustness": self._eval_t4_robustness(),
            "b1_arabic": self._eval_b1_arabic(),
            "b2_bent_wasla": self._eval_b2_bent(),
            "snapshots_generated": self._generate_10_snapshots(),
            "t1_real_snapshots": self._eval_t1_real_snapshots(),
            "total_eval_seconds": round(time.perf_counter() - t_start, 2),
        }
        self._save_json(os.path.join(self.out_dir, "evaluation_summary.json"), summary)
        from .benchmark import run_holdout, run_sequence  # local: benchmark imports this module
        summary["heldout_fonts"] = run_holdout(self.out_dir)
        summary['end_to_end_sequence'] = run_sequence(os.path.join(self.out_dir, 'sequence'))
        self._save_json(os.path.join(self.out_dir, "evaluation_summary.json"), summary)
        print(f"[EVAL] Synthetic evaluation artifacts written to '{self.out_dir}/'.")
        return summary
