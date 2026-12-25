

from __future__ import annotations

import csv
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .benchmark import WORDS, make_app
from .source import VideoSource
from .utils import backend_name, set_t6
from . import t6_numpy as t6

TOLERANCES = {
    "homography_reproj_px": 1.0,   # mean reprojection error, same points
    "warp_max_abs": 2.0,           # grey levels, uint8
    "warp_mean_abs": 0.25,         # grey levels, uint8
    "ncc_peak": 1e-3,              # absolute score difference at the peak
    "ncc_map_max": 1e-2,           # largest absolute difference over the map
    "mask_iou": 0.995,             # morphology masks
    "cc_count_ratio": 1.0,         # component counts must match exactly
}


# ---------------------------------------------------------------- input loading

def _load_frames(source: str, words: List[str], arabic: bool, bent: bool,
                 max_frames: int = 120):
    """Read consecutive frames, the way a camera would deliver them.

    Consecutive frames matter: the tracker's stability gate and the frame voter
    both assume frame-to-frame continuity, so sampling every n-th frame changes
    the behaviour being compared.
    """
    vs = VideoSource(source, words, arabic=arabic, bent=bent)
    meta = {"source": str(source), "mode": vs.mode, "src_fps": round(float(vs.src_fps), 2)}
    total = 0
    if vs.mode == "video" and vs.cap is not None:
        total = int(vs.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames, i = [], 0
    while len(frames) < max_frames:
        ok, frame = vs.read()
        if not ok or frame is None:
            break
        frames.append(frame)
        i += 1
        if vs.mode == "image":
            break
    vs.release()
    meta.update({"frames_in_source": total, "frames_read": i,
                 "frames_used": len(frames), "consecutive": True,
                 "frame_size": [int(frames[0].shape[1]), int(frames[0].shape[0])] if frames else None})
    return frames, meta


# ---------------------------------------------------------------- helpers

def _timed(fn, repeats: int = 3):
    best = float("inf")
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1000.0, out


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a = a > 0
    b = b > 0
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(a & b)) / union


def _orb_correspondences(a: np.ndarray, b: np.ndarray, max_matches: int = 220):
    orb = cv2.ORB_create(600)
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) if b.ndim == 3 else b
    k1, d1 = orb.detectAndCompute(ga, None)
    k2, d2 = orb.detectAndCompute(gb, None)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return None, None
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(d1, d2), key=lambda m: m.distance)[:max_matches]
    if len(matches) < 8:
        return None, None
    src = np.float32([k1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    return src, dst


def _reproj_stats(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> Tuple[float, float]:
    if H is None:
        return float("nan"), float("nan")
    proj = t6.apply_homography(H, np.asarray(src, np.float64).reshape(-1, 2))
    err = np.linalg.norm(proj - np.asarray(dst, np.float64).reshape(-1, 2), axis=1)
    err = err[np.isfinite(err)]
    if err.size == 0:
        return float("nan"), float("nan")
    return float(err.mean()), float(err.max())


def _component_agreement(lab_a: np.ndarray, lab_b: np.ndarray, n_a: int, n_b: int) -> dict:
    """Greedy IoU matching between the two labellings (background excluded)."""
    pairs = 0
    matched = 0
    ious = []
    for i in range(1, n_a):
        mask = lab_a == i
        area = int(mask.sum())
        if area == 0:
            continue
        overlap = np.bincount(lab_b[mask], minlength=n_b)
        overlap[0] = 0
        j = int(np.argmax(overlap))
        if overlap[j] == 0:
            continue
        pairs += 1
        inter = int(overlap[j])
        union = area + int((lab_b == j).sum()) - inter
        iou = inter / union if union else 0.0
        ious.append(iou)
        if iou >= 0.5:
            matched += 1
    return {
        "components_a": int(n_a - 1),
        "components_b": int(n_b - 1),
        "matched_iou_ge_0.5": int(matched),
        "matched_fraction": round(matched / pairs, 4) if pairs else None,
        "median_iou": round(float(np.median(ious)), 4) if ious else None,
    }


# ---------------------------------------------------------------- main entry

def run_comparison(out_dir: str = "results", source: str = "demo",
                   words: Optional[List[str]] = None, arabic: bool = False,
                   bent: bool = False, max_frames: int = 120, seed: int = 7) -> dict:
    words = words or WORDS
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames, meta = _load_frames(source, words, arabic, bent, max_frames)
    if not frames:
        raise ValueError("No frames could be read from the given source")
    rows = []

    # ---------- 1. full pipeline, both paths
    def run_pipeline(use_t6: bool):
        set_t6(use_t6)
        work = Path(tempfile.mkdtemp(prefix="t6_work_"))
        try:
            app = make_app(work, words, arabic, bent)
            per_frame = []
            first_grid = None
            states = set()
            hits_per_frame = []
            mats = []
            dims = set()
            grid_count = 0
            for idx, frame in enumerate(frames):
                t0 = time.perf_counter()
                app.process_frame(frame)
                per_frame.append((time.perf_counter() - t0) * 1000.0)
                states.add(app.state)
                hits_per_frame.append(frozenset(h.word for h in app.hits))
                mats.append(None if (app.voter is None or app.voter.mat is None)
                            else tuple("".join(r) for r in app.voter.mat))
                if app.grid is not None:
                    grid_count += 1
                    dims.add((app.grid.rows, app.grid.cols))
                if first_grid is None and app.grid is not None:
                    first_grid = {"frame": idx, "H": app.grid.H.copy(),
                                  "size": tuple(app.grid.size), "corners": app.grid.corners.copy(),
                                  "rows": app.grid.rows, "cols": app.grid.cols}
            stage_ms = {name: round(app.timer.stage_ms(name), 3)
                        for name in ("search", "read", "prep", "track", "render")}
            result = {
                "backend": backend_name(),
                "frames": len(frames),
                "median_ms": round(float(np.median(per_frame)), 3),
                "p95_ms": round(float(np.percentile(per_frame, 95)), 3),
                "total_s": round(float(np.sum(per_frame)) / 1000.0, 3),
                "stage_ms_median": stage_ms,
                "states": sorted(states),
                "grid_frames": grid_count,
                "grid_dims": sorted(f"{r}x{c}" for r, c in dims),
                "words": sorted({h.word for h in app.hits}),
                "words_seen": sorted({w for s in hits_per_frame for w in s}),
                "frames_with_words": int(sum(1 for s in hits_per_frame if s)),
                "first_grid": first_grid,
                "_hits": hits_per_frame,
                "_mats": mats,
            }
            app.src.release()
            return result
        finally:
            set_t6(False)
            shutil.rmtree(work, ignore_errors=True)

    cv_run = run_pipeline(False)
    np_run = run_pipeline(True)

    # ---------- 2. homography estimation on the same points
    grid_info = cv_run["first_grid"] or np_run["first_grid"]
    homo = {"available": False}
    warp_canvas = None
    if len(frames) >= 2:
        src_pts, dst_pts = _orb_correspondences(frames[0], frames[1])
    else:
        src_pts, dst_pts = None, None
    if src_pts is not None:
        t_cv, (H_cv, m_cv) = _timed(lambda: cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0), 3)
        t_np, (H_np, m_np) = _timed(
            lambda: t6.ransac_homography(np.asarray(src_pts, np.float64).reshape(-1, 2),
                                         np.asarray(dst_pts, np.float64).reshape(-1, 2),
                                         thresh=3.0, max_iters=2000), 3)
        common = None
        if m_cv is not None and m_np is not None:
            common = (m_cv.ravel().astype(bool) & m_np.ravel().astype(bool))
        use = common if (common is not None and common.sum() >= 6) else None
        if use is not None:
            mean_cv, max_cv = _reproj_stats(H_cv, src_pts[use], dst_pts[use])
            mean_np, max_np = _reproj_stats(H_np, src_pts[use], dst_pts[use])
            homo = {
                "available": True,
                "matches": int(src_pts.shape[0]),
                "inliers_cv2": int(m_cv.sum()),
                "inliers_numpy": int(m_np.sum()),
                "common_inliers": int(use.sum()),
                "reproj_mean_cv2_px": round(mean_cv, 4),
                "reproj_mean_numpy_px": round(mean_np, 4),
                "reproj_max_cv2_px": round(max_cv, 4),
                "reproj_max_numpy_px": round(max_np, 4),
                "cv2_ms": round(t_cv, 3),
                "numpy_ms": round(t_np, 3),
            }
            rows.append({"stage": "homography_ransac", "metric": "reproj_mean_px",
                         "opencv_ms": round(t_cv, 3), "t6_ms": round(t_np, 3),
                         "opencv_value": round(mean_cv, 4), "t6_value": round(mean_np, 4),
                         "abs_diff": round(abs(mean_cv - mean_np), 4),
                         "tolerance": TOLERANCES["homography_reproj_px"],
                         "agrees": bool(abs(mean_cv - mean_np) <= TOLERANCES["homography_reproj_px"])})
        # Warp the first frame into the second frame's geometry: same input, both paths.
        Hw = H_cv if H_cv is not None else H_np
        if Hw is not None:
            dsize = (frames[1].shape[1], frames[1].shape[0])
            warp_canvas = (frames[0], Hw, dsize)

    # ---------- 3. warping
    if warp_canvas is None and grid_info is not None:
        warp_canvas = (frames[grid_info["frame"]], grid_info["H"], grid_info["size"])
    if warp_canvas is not None:
        img, Hw, dsize = warp_canvas
        t_cv, w_cv = _timed(lambda: cv2.warpPerspective(img, Hw, dsize, flags=cv2.INTER_LINEAR), 3)
        t_np, w_np = _timed(lambda: t6.warp_perspective(img, Hw, dsize, interp="linear"), 3)
        if w_cv.shape == w_np.shape:
            d = np.abs(w_cv.astype(np.int16) - w_np.astype(np.int16))
            wmax, wmean = float(d.max()), float(d.mean())
        else:
            wmax = wmean = float("nan")
        rows.append({"stage": "warp", "metric": "max_abs_diff",
                     "opencv_ms": round(t_cv, 3), "t6_ms": round(t_np, 3),
                     "opencv_value": None, "t6_value": None,
                     "abs_diff": round(wmax, 4), "tolerance": TOLERANCES["warp_max_abs"],
                     "agrees": bool(wmax <= TOLERANCES["warp_max_abs"])})
        rows.append({"stage": "warp", "metric": "mean_abs_diff",
                     "opencv_ms": round(t_cv, 3), "t6_ms": round(t_np, 3),
                     "opencv_value": None, "t6_value": None,
                     "abs_diff": round(wmean, 5), "tolerance": TOLERANCES["warp_mean_abs"],
                     "agrees": bool(wmean <= TOLERANCES["warp_mean_abs"])})
        warp_stats = {"size": [int(dsize[0]), int(dsize[1])],
                      "cv2_ms": round(t_cv, 3), "numpy_ms": round(t_np, 3),
                      "max_abs_diff": round(wmax, 4), "mean_abs_diff": round(wmean, 5)}
        canvas_gray = cv2.cvtColor(w_cv, cv2.COLOR_BGR2GRAY)
    else:
        warp_stats = {"available": False}
        canvas_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)

    # ---------- 4. NCC template matching
    gh, gw = canvas_gray.shape
    th = max(16, min(48, gh // 8))
    tw = max(16, min(48, gw // 8))
    best = None
    for yy in range(0, gh - th, max(8, th // 2)):
        for xx in range(0, gw - tw, max(8, tw // 2)):
            win = canvas_gray[yy:yy + th, xx:xx + tw]
            score = float(win.std())
            if best is None or score > best[0]:
                best = (score, yy, xx)
    ncc = {"available": False}
    if best is not None:
        _, ty, tx = best
        templ = canvas_gray[ty:ty + th, tx:tx + tw]
        t_cv, m_cv = _timed(lambda: cv2.matchTemplate(canvas_gray, templ, cv2.TM_CCOEFF_NORMED), 3)
        t_np, m_np = _timed(lambda: t6.ncc_match(canvas_gray, templ), 3)
        peak_cv, peak_np = float(m_cv.max()), float(m_np.max())
        loc_cv = tuple(int(v) for v in np.unravel_index(int(m_cv.argmax()), m_cv.shape))
        loc_np = tuple(int(v) for v in np.unravel_index(int(m_np.argmax()), m_np.shape))
        map_max = float(np.abs(m_cv.astype(np.float64) - m_np).max()) if m_cv.shape == m_np.shape else float("nan")
        # Referee: the direct (non-FFT) definition of the same statistic on a crop,
        # so a disagreement can be attributed to one implementation or the other.
        ch, cw = min(96, gh), min(96, gw)
        crop = canvas_gray[:ch, :cw]
        th2, tw2 = max(8, min(24, ch // 3)), max(8, min(24, cw // 3))
        tpl2 = crop[ch // 4:ch // 4 + th2, cw // 4:cw // 4 + tw2]
        ref_cv = cv2.matchTemplate(crop, tpl2, cv2.TM_CCOEFF_NORMED)
        ref_np = t6.ncc_match(crop, tpl2)
        W = np.lib.stride_tricks.sliding_window_view(crop.astype(np.float64), tpl2.shape)
        Wc = W - W.mean(axis=(2, 3), keepdims=True)
        Tc = tpl2.astype(np.float64) - float(tpl2.mean())
        den = np.sqrt((Wc ** 2).sum(axis=(2, 3)) * (Tc ** 2).sum())
        direct = np.where(den > 1e-12, (Wc * Tc).sum(axis=(2, 3)) / np.maximum(den, 1e-12), 0.0)
        ref_check = {"crop": [int(cw), int(ch)], "template": [int(tw2), int(th2)],
                     "cv2_vs_direct_max": round(float(np.abs(ref_cv - direct).max()), 10),
                     "numpy_vs_direct_max": round(float(np.abs(ref_np - direct).max()), 10)}
        ncc = {"available": True, "template": [int(tw), int(th)], "search_area": [int(gw), int(gh)],
               "peak_cv2": round(peak_cv, 6), "peak_numpy": round(peak_np, 6),
               "peak_abs_diff": round(abs(peak_cv - peak_np), 8),
               "map_max_abs_diff": round(map_max, 8),
               "argmax_cv2": list(loc_cv), "argmax_numpy": list(loc_np),
               "argmax_same": bool(loc_cv == loc_np),
               "direct_reference": ref_check,
               "cv2_ms": round(t_cv, 3), "numpy_ms": round(t_np, 3)}
        rows.append({"stage": "template_matching_ncc", "metric": "peak_score_diff",
                     "opencv_ms": round(t_cv, 3), "t6_ms": round(t_np, 3),
                     "opencv_value": round(peak_cv, 6), "t6_value": round(peak_np, 6),
                     "abs_diff": round(abs(peak_cv - peak_np), 8),
                     "tolerance": TOLERANCES["ncc_peak"],
                     "agrees": bool(abs(peak_cv - peak_np) <= TOLERANCES["ncc_peak"])})
        rows.append({"stage": "template_matching_ncc", "metric": "map_max_abs_diff",
                     "opencv_ms": round(t_cv, 3), "t6_ms": round(t_np, 3),
                     "opencv_value": None, "t6_value": None,
                     "abs_diff": round(map_max, 8), "tolerance": TOLERANCES["ncc_map_max"],
                     "agrees": bool(map_max <= TOLERANCES["ncc_map_max"])})

    # ---------- 5. morphology + connected components
    _, binary = cv2.threshold(canvas_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k3 = np.ones((3, 3), np.uint8)
    k7 = np.ones((7, 7), np.uint8)

    def morph_cv():
        m = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k3)
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k7)

    def morph_np():
        m = t6.morphology(binary, "open", k3)
        return t6.morphology(m, "close", k7)

    t_cv, m_cv = _timed(morph_cv, 3)
    t_np, m_np = _timed(morph_np, 3)
    iou = _iou(m_cv, m_np)
    diff_px = int(np.count_nonzero((m_cv > 0) != (m_np > 0)))
    rows.append({"stage": "morphology_open3_close7", "metric": "mask_iou",
                 "opencv_ms": round(t_cv, 3), "t6_ms": round(t_np, 3),
                 "opencv_value": None, "t6_value": None,
                 "abs_diff": round(1.0 - iou, 6), "tolerance": round(1.0 - TOLERANCES["mask_iou"], 6),
                 "agrees": bool(iou >= TOLERANCES["mask_iou"])})

    t_cc_cv, (n_cv, lab_cv, st_cv, ce_cv) = _timed(
        lambda: cv2.connectedComponentsWithStats(m_cv, connectivity=8), 3)
    t_cc_np, (n_np, lab_np, st_np, ce_np) = _timed(lambda: t6.connected_components(m_np, 8), 3)
    agree = _component_agreement(lab_cv, lab_np, n_cv, n_np)
    rows.append({"stage": "connected_components", "metric": "component_count",
                 "opencv_ms": round(t_cc_cv, 3), "t6_ms": round(t_cc_np, 3),
                 "opencv_value": int(n_cv - 1), "t6_value": int(n_np - 1),
                 "abs_diff": int(abs((n_cv - 1) - (n_np - 1))),
                 "tolerance": 0,
                 "agrees": bool((n_cv - 1) == (n_np - 1))})
    morph_cc = {"binary_pixels": int(np.count_nonzero(binary)),
                "mask_iou": round(iou, 6), "differing_pixels": diff_px,
                "morph_cv2_ms": round(t_cv, 3), "morph_numpy_ms": round(t_np, 3),
                "components": agree,
                "cc_cv2_ms": round(t_cc_cv, 3), "cc_numpy_ms": round(t_cc_np, 3)}

    # ---------- 6. pipeline stage table rows
    stage_rows = {}
    for name in ("search", "read", "prep", "track", "render"):
        cv_ms = cv_run["stage_ms_median"].get(name, 0.0)
        np_ms = np_run["stage_ms_median"].get(name, 0.0)
        stage_rows[name] = {"opencv_ms": cv_ms, "t6_ms": np_ms,
                            "ratio": round(np_ms / cv_ms, 3) if cv_ms else None}
        rows.append({"stage": f"pipeline_{name}", "metric": "stage_median_ms",
                     "opencv_ms": cv_ms, "t6_ms": np_ms,
                     "opencv_value": cv_ms, "t6_value": np_ms,
                     "abs_diff": round(np_ms - cv_ms, 3), "tolerance": None,
                     "agrees": None})

    # ---------- 7. end-to-end agreement
    keys = ("frames", "median_ms", "p95_ms", "total_s", "states", "words", "words_seen",
            "frames_with_words", "grid_frames", "grid_dims")
    hits_a, hits_b = cv_run["_hits"], np_run["_hits"]
    mats_a, mats_b = cv_run["_mats"], np_run["_mats"]
    pairs = [(x, y) for x, y in zip(mats_a, mats_b) if x and y]
    cell_diff = [sum(1 for rx, ry in zip(x, y) for p, q in zip(rx, ry) if p != q) / max(1, len(x) * len(x[0]))
                 for x, y in pairs]
    e2e = {
        "opencv": {k: cv_run[k] for k in keys},
        "numpy_t6": {k: np_run[k] for k in keys},
        "frame_ms_ratio": round(np_run["median_ms"] / cv_run["median_ms"], 2) if cv_run["median_ms"] else None,
        "words_agree": sorted(cv_run["words"]) == sorted(np_run["words"]),
        "grid_found_both": bool(cv_run["first_grid"] and np_run["first_grid"]),
        "per_frame_hit_sets_agree": int(sum(1 for x, y in zip(hits_a, hits_b) if x == y)),
        "per_frame_hit_sets_compared": len(hits_a),
        "voted_matrix_frames_compared": len(pairs),
        "voted_matrix_identical_frames": int(sum(1 for x, y in pairs if x == y)),
        "voted_matrix_mean_cell_diff_pct": round(100.0 * float(np.mean(cell_diff)), 2) if cell_diff else None,
    }
    result = {
        "data_origin": ("synthetic demo frames" if meta["mode"] == "demo"
                        else "frames decoded from the supplied input"),
        "input": meta,
        "backend_switch": "solver.set_t6",
        "tolerances": TOLERANCES,
        "homography": homo,
        "warp": warp_stats,
        "template_matching_ncc": ncc,
        "morphology_and_components": morph_cc,
        "pipeline_stages": stage_rows,
        "end_to_end": e2e,
        "rows": rows,
    }

    tag = "demo" if meta["mode"] == "demo" else Path(str(source)).stem.replace(" ", "_")[:40] or "input"
    _write_outputs(out, result, tag)
    return result


def _write_outputs(out: Path, result: dict, tag: str) -> None:
    fields = ["stage", "metric", "opencv_ms", "t6_ms", "opencv_value", "t6_value",
              "abs_diff", "tolerance", "agrees"]
    payloads = [out / "t6_comparison"]
    tagged = out / f"t6_comparison_{tag}"
    if tagged != payloads[0]:
        payloads.append(tagged)
    for base in payloads:
        with (base.with_suffix(".csv")).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for row in result["rows"]:
                w.writerow({k: row.get(k) for k in fields})
        base.with_suffix(".json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


def format_table(result: dict) -> str:
    """Plain side-by-side table for the console: agreement first, then timing."""
    fmt = lambda v: "" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))
    agree_rows = [r for r in result["rows"] if r.get("agrees") is not None]
    time_rows = [r for r in result["rows"] if r.get("agrees") is None]
    lines = ["AGREEMENT (same functionality)"]
    head = f"  {'stage':<26}{'metric':<20}{'OpenCV':>12}{'NumPy T6':>12}{'diff':>10}{'tol':>8}  ok"
    lines += [head, "  " + "-" * (len(head) - 2)]
    for row in agree_rows:
        ok = "yes" if row["agrees"] else "NO"
        lines.append(f"  {row['stage']:<26}{row['metric']:<20}{fmt(row.get('opencv_value')):>12}"
                     f"{fmt(row.get('t6_value')):>12}{fmt(row.get('abs_diff')):>10}"
                     f"{fmt(row.get('tolerance')):>8}  {ok}")
    passed = sum(1 for r in agree_rows if r["agrees"])
    lines.append(f"  {passed}/{len(agree_rows)} agreement checks within tolerance")
    lines += ["", "TIMING (median of 3 runs per stage, ms)"]
    head2 = f"  {'stage':<26}{'OpenCV':>10}{'NumPy T6':>10}{'T6/OpenCV':>11}"
    lines += [head2, "  " + "-" * (len(head2) - 2)]
    for row in time_rows:
        ratio = (row["t6_ms"] / row["opencv_ms"]) if row.get("opencv_ms") else None
        lines.append(f"  {row['stage']:<26}{row.get('opencv_ms', 0):>10.3f}{row.get('t6_ms', 0):>10.3f}"
                     f"{(f'x{ratio:.2f}' if ratio else ''):>11}")
    e2e = result["end_to_end"]
    lines.append("")
    lines.append(f"  frames: {e2e['opencv']['frames']}  median frame ms "
                 f"OpenCV={e2e['opencv']['median_ms']} NumPy={e2e['numpy_t6']['median_ms']} "
                 f"(x{e2e['frame_ms_ratio']})")
    lines.append(f"  grid frames OpenCV={e2e['opencv']['grid_frames']} NumPy={e2e['numpy_t6']['grid_frames']} "
                 f"dims={e2e['opencv']['grid_dims']}")
    lines.append(f"  words OpenCV={e2e['opencv']['words']}")
    lines.append(f"        NumPy ={e2e['numpy_t6']['words']}  final-set agree={e2e['words_agree']}")
    lines.append(f"  per-frame hit sets equal on {e2e['per_frame_hit_sets_agree']}/"
                 f"{e2e['per_frame_hit_sets_compared']} frames; voted matrix identical on "
                 f"{e2e['voted_matrix_identical_frames']}/{e2e['voted_matrix_frames_compared']} "
                 f"(mean cell diff {e2e['voted_matrix_mean_cell_diff_pct']}%)")
    return "\n".join(lines)
