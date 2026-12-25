

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import PATCH, DIRS_EN, DIRS_AR
from .utils import warp_perspective, morphology, connected_components, to_gray, get_perspective_transform
from .t1_pipeline import apply_threshold, apply_filter, apply_edges, ImageEnhancer



def order_corners(pts: np.ndarray) -> np.ndarray:
    """Angle-sorted clockwise ordering [TL, TR, BR, BL] immune to exact 45-degree ambiguities."""
    p = np.asarray(pts, np.float32).reshape(4, 2)
    c = p.mean(axis=0)
    angles = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    ordered = p[np.argsort(angles)]
    sums = ordered[:, 0] + ordered[:, 1]
    tl_idx = int(np.lexsort((ordered[:, 0], ordered[:, 1], sums))[0])
    return np.roll(ordered, -tl_idx, axis=0).astype(np.float32)


def align_corners(quad: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Choose the cyclic corner correspondence closest to the previous/predicted pose."""
    variants = [np.roll(quad, i, axis=0) for i in range(4)]
    return min(variants, key=lambda v: float(np.sum((v - reference) ** 2)))


def homography(quad: np.ndarray, w: int, h: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if w <= 0 or h <= 0:
        return None, None
    quad = np.asarray(quad, np.float32).reshape(4, 2)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    try:
        H = get_perspective_transform(quad, dst)
    except cv2.error:
        return None, None
    if H is None or not np.all(np.isfinite(H)) or abs(float(np.linalg.det(H))) < 1e-9:
        return None, None
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None, None
    if not np.all(np.isfinite(Hinv)):
        return None, None
    return H, Hinv


def is_valid_quad(quad: np.ndarray, min_area: float = 80.0, min_side: float = 12.0,
                  frame_shape: Optional[Tuple[int, int]] = None) -> bool:
    quad = np.asarray(quad, np.float32).reshape(4, 2)
    if not np.all(np.isfinite(quad)):
        return False
    if cv2.contourArea(quad) < min_area:
        return False
    sides = [float(np.linalg.norm(quad[i] - quad[(i + 1) % 4])) for i in range(4)]
    if min(sides) < min_side:
        return False
    if max(sides) / max(min(sides), 1e-6) > 4.2:
        return False
    for i in range(4):
        for j in range(i + 1, 4):
            if np.linalg.norm(quad[i] - quad[j]) < min_side * 0.45:
                return False
    if frame_shape is not None:
        H_f, W_f = frame_shape[:2]
        # Reject wildly diverged off-screen poses
        if np.any(quad[:, 0] < -0.5 * W_f) or np.any(quad[:, 0] > 1.5 * W_f):
            return False
        if np.any(quad[:, 1] < -0.5 * H_f) or np.any(quad[:, 1] > 1.5 * H_f):
            return False
    return bool(cv2.isContourConvex(quad.astype(np.int32)))


def quad_candidates(binary: np.ndarray, gray: Optional[np.ndarray] = None,
                    min_ratio: float = 0.015, max_c: int = 16) -> List[np.ndarray]:


    aimg = float(binary.shape[0] * binary.shape[1])
    sources = [binary]
    if gray is not None:
        # Pass 2: Adaptive Canny edges
        edges = apply_edges(cv2.GaussianBlur(gray, (5, 5), 0), 2)
        edges = morphology(edges, 'dilate', np.ones((3, 3), np.uint8))
        sources.append(edges)
        # Pass 3: Illumination-normalized adaptive threshold for severe shadows
        if float(gray.std()) < 55.0:
            norm = ImageEnhancer.normalize_illumination(gray, kernel_frac=0.18)
            sources.append(apply_threshold(norm, 1))

    raw_quads = []
    for src in sources:
        cnts, _ = cv2.findContours(src, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:max_c]:
            area = cv2.contourArea(c)
            if area < min_ratio * aimg or area > 0.96 * aimg:
                continue
            peri = cv2.arcLength(c, True)
            quad = None
            for eps in (0.02, 0.03, 0.045):
                ap = cv2.approxPolyDP(c, eps * peri, True)
                if len(ap) == 4:
                    quad = ap.reshape(4, 2).astype(np.float32)
                    break
            if quad is None:
                rect = cv2.minAreaRect(c)
                if rect[1][0] < 22 or rect[1][1] < 22:
                    continue
                if area / max(rect[1][0] * rect[1][1], 1.0) < 0.68:
                    continue
                quad = cv2.boxPoints(rect).astype(np.float32)
            quad = order_corners(quad)
            x, y, w_, h_ = cv2.boundingRect(quad.astype(np.int32))
            if not (0.42 <= w_ / float(max(h_, 1)) <= 2.4):
                continue
            if is_valid_quad(quad, min_area=min_ratio * aimg, min_side=18.0):
                raw_quads.append(quad)

    unique = []
    for q in raw_quads:
        if all(float(np.mean(np.linalg.norm(q - u, axis=1))) > 10.0 for u in unique):
            unique.append(q)

    return unique


def count_letters(binw: np.ndarray) -> int:
    h, w = binw.shape[:2]
    my, mx = max(2, int(0.03 * h)), max(2, int(0.03 * w))
    inner = binw[my:h - my, mx:w - mx]
    n, _, stats, _ = connected_components(inner, 8)
    if n <= 1:
        return 0
    a = stats[1:, cv2.CC_STAT_AREA].astype(np.float32)
    ws = stats[1:, cv2.CC_STAT_WIDTH].astype(np.float32)
    hs = stats[1:, cv2.CC_STAT_HEIGHT].astype(np.float32)
    valid = (a >= 6) & (ws < 0.32 * w) & (hs < 0.32 * h)
    a = a[valid]
    if len(a) == 0:
        return 0
    ref = float(np.percentile(a, 70))
    if ref < 6:
        return 0
    return int(((a > 0.28 * ref) & (a < 3.6 * ref)).sum())


def _projection_period_score(profile: np.ndarray, n: int) -> float:
    L = len(profile)
    if n < 5 or L < n * 6:
        return -1.0
    cell = L / float(n)
    centers, valleys = [], []
    for i in range(n):
        c0 = int((i + 0.18) * cell)
        c1 = int((i + 0.82) * cell)
        centers.append(float(profile[c0:c1].mean()) if c1 > c0 else 0.0)
        if i > 0:
            v0 = max(0, int(i * cell - 0.12 * cell))
            v1 = min(L, int(i * cell + 0.12 * cell))
            valleys.append(float(profile[v0:v1].min()) if v1 > v0 else 0.0)

    c_arr = np.asarray(centers, np.float32)
    v_arr = np.asarray(valleys, np.float32)
    c_mean = float(c_arr.mean())
    if c_mean < 1e-4:
        return -1.0
    v_mean = float(v_arr.mean())
    contrast = (c_mean - v_mean) / (c_mean + 1e-6)
    occupancy = float((c_arr > 0.28 * c_mean).mean())
    uniformity = max(0.0, 1.0 - float(c_arr.std()) / (c_mean + 1e-6))
    return 0.55 * contrast + 0.35 * occupancy + 0.10 * uniformity


def estimate_size(binw: np.ndarray, lo: int = 8, hi: int = 16,
                  n_letters: Optional[int] = None) -> Tuple[int, int, float, float]:
    h, w = binw.shape[:2]
    my, mx = max(2, int(0.025 * h)), max(2, int(0.025 * w))
    inner = binw[my:h - my, mx:w - mx]
    pr = inner.mean(axis=1) / 255.0
    pc = inner.mean(axis=0) / 255.0

    def best_n(profile: np.ndarray) -> Tuple[int, float]:
        best_val, best_k = -1e9, lo
        for k in range(lo, hi + 1):
            sc = _projection_period_score(profile, k)
            if n_letters and n_letters > 0:
                sc -= 0.15 * abs(k * k - n_letters) / float(max(n_letters, k * k))
            if sc > best_val:
                best_val, best_k = sc, k
        return best_k, best_val

    rows, rs = best_n(pr)
    cols, cs = best_n(pc)
    ink = float((inner > 0).mean())
    return rows, cols, 0.5 * (rs + cs), ink


def grid_fill(binw: np.ndarray, rows: int, cols: int) -> float:
    h, w = binw.shape[:2]
    ch, cw = h / float(rows), w / float(cols)
    cnt = tot = 0
    for r in range(rows):
        for c in range(cols):
            y0, y1 = int((r + 0.16) * ch), int((r + 0.84) * ch)
            x0, x1 = int((c + 0.16) * cw), int((c + 0.84) * cw)
            if y1 <= y0 or x1 <= x0:
                continue
            tot += 1
            if binw[y0:y1, x0:x1].mean() > 5.0:
                cnt += 1
    return cnt / float(max(tot, 1))


def remove_grid_lines(ink: np.ndarray) -> np.ndarray:
    """Remove narrow horizontal/vertical ruling longer than a typical letter."""
    h, w = ink.shape
    horiz = morphology(ink, 'open', np.ones((1, max(7, w // 6)), np.uint8))
    vert = morphology(ink, 'open', np.ones((max(7, h // 6), 1), np.uint8))
    return cv2.bitwise_and(ink, cv2.bitwise_not(cv2.bitwise_or(horiz, vert)))


def lattice_support(ink: np.ndarray, rows: int, cols: int, arabic: bool = False) -> Optional[float]:
    """Confirm regularly spaced isolated bodies, not just ink in text/noise boxes."""
    h, w = ink.shape
    bw = ink.copy()
    m = max(2, round(min(h, w) * 0.027))
    bw[:m] = bw[-m:] = bw[:, :m] = bw[:, -m:] = 0
    _, _, cc, cent = connected_components(bw, 8)
    ux, uy = w / cols, h / rows
    bodies = {}
    offsets = []
    ar_components: Dict[Tuple[int, int], List[Tuple[int, float, float]]] = {}
    min_height = 0.15 if arabic else 0.23
    for (_, _, sw, sh, area), (x, y) in zip(cc[1:], cent[1:]):
        if not (min_height <= sh / uy <= .88 and .055 <= sw / ux <= .96 and .009 <= area / (ux * uy) <= .60):
            continue
        rr, c = int(y // uy), int(x // ux)
        dx, dy = abs(x / ux - c - .5), abs(y / uy - rr - .5)
        if arabic:
            ar_components.setdefault((rr, c), []).append((int(area), dx, dy))
        else:
            offsets.append((dx, dy))
            if dx < .28 and dy < .25:
                bodies[(rr, c)] = bodies.get((rr, c), 0) + 1
    # A dot is not a second glyph. Count the dominant contour per Arabic cell;
    # a similarly sized second centered contour still counts against the lattice.
    for pos, components in ar_components.items():
        largest, *others = sorted(components, reverse=True)
        area, dx, dy = largest
        offsets.append((dx, dy))
        if dx < .28 and dy < .34:
            bodies[pos] = 1 + sum(a >= .50 * area and u < .28 and v < .34 for a, u, v in others)
    total = rows * cols
    coverage = len(bodies) / total
    duplicates = sum(n > 1 for n in bodies.values()) / total
    if not offsets or coverage < (.50 if arabic else .57) or duplicates > .12:
        return None
    offset_x, offset_y = np.mean(offsets, axis=0)
    if offset_x > .21 or offset_y > (.29 if arabic else .21):
        return None
    return coverage - duplicates


def grid_frame_candidates(gray: Optional[np.ndarray], max_c: int = 4) -> List[np.ndarray]:
    """Candidate quads from the grid's own ruled lines, for a page the frame crops.

    The page edge cannot close into a quadrilateral when the paper runs off the image, so
    the page-anchored search finds nothing however good the light is. The grid frame is a
    rectangle of long straight ruled lines and it sits inside the frame. This finds that
    rectangle: estimate the dominant line direction, rotate so the rules are axis aligned,
    keep the long horizontal and vertical strokes, drop every component that touches the
    frame edge (that is the cropped page, not the grid), and take the rectangle around what
    is left. The candidate then goes through the same gates as any page candidate.

    Nothing here reads colour or brightness: it is a property of the printed sheet, so it
    applies in any light. It returns at most ``max_c`` quads, largest first.
    """
    if gray is None or gray.size == 0:
        return []
    H, W = gray.shape[:2]
    try:
        edges = apply_edges(cv2.GaussianBlur(gray, (5, 5), 0), 2)
        segs = cv2.HoughLinesP(edges, 1, np.pi / 180.0,
                               threshold=max(40, int(0.15 * min(H, W))),
                               minLineLength=int(0.12 * min(H, W)), maxLineGap=8)
    except cv2.error:
        return []
    if segs is None:
        return []
    segs = segs.reshape(-1, 4).astype(np.float32)
    lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    angs = (np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])) + 90.0) % 90.0
    # dominant direction: the 90-degree-folded angle carrying the most line length
    bins = np.round(angs / 3.0).astype(int)
    best_bin, best_len = 0, -1.0
    for b in np.unique(bins):
        tot = float(lens[bins == b].sum())
        if tot > best_len:
            best_bin, best_len = int(b), tot
    sel = bins == best_bin
    if not np.any(sel):
        return []
    angle = float(np.mean(angs[sel])) - 90.0
    centre = (W / 2.0, H / 2.0)
    M = cv2.getRotationMatrix2D(centre, angle, 1.0)
    rot = cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    b = apply_threshold(rot, 1)
    lh = max(15, W // 6)
    lv = max(15, H // 6)
    long_lines = cv2.bitwise_or(
        cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((1, lh), np.uint8)),
        cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((lv, 1), np.uint8)),
    )
    n, lab, stats, _ = cv2.connectedComponentsWithStats(long_lines, 8)
    keep = np.zeros_like(long_lines)
    for i in range(1, n):
        x, y, w_, h_, a = stats[i]
        if a < 120:
            continue
        if x <= 2 or y <= 2 or x + w_ >= W - 2 or y + h_ >= H - 2:
            continue  # touches the frame edge: the cropped page, not the grid
        keep[lab == i] = 255
    if not np.any(keep):
        return []
    # group the kept lines into rectangles by connected region, largest first
    n2, lab2, stats2, _ = cv2.connectedComponentsWithStats(cv2.dilate(keep, np.ones((9, 9), np.uint8)), 8)
    order = sorted(range(1, n2), key=lambda i: -stats2[i, cv2.CC_STAT_AREA])
    quads: List[np.ndarray] = []
    Minv = cv2.invertAffineTransform(M)
    for i in order[:max_c]:
        ys, xs = np.where(lab2 == i)
        if xs.size < 40:
            continue
        rect = cv2.minAreaRect(np.stack([xs, ys], axis=1).astype(np.float32))
        if min(rect[1]) < 24:
            continue
        box = cv2.boxPoints(rect).astype(np.float32)
        back = (Minv[:, :2] @ box.T).T + Minv[:, 2]
        back = order_corners(back.astype(np.float32))
        x, y, w_, h_ = cv2.boundingRect(back.astype(np.int32))
        if not (0.45 <= w_ / float(max(h_, 1)) <= 2.2):
            continue
        if not is_valid_quad(back, min_area=0.02 * H * W, min_side=18.0):
            continue
        quads.append(back)
    return quads


# The grid's own printed border as a last-resort candidate source, for a sheet the camera has
# cropped. Off by default: it won 0 of 194 sampled frames of the 720p close-approach clip and
# 0 of the 14 photographs, and it is the expensive half of a failed detection. Set to True for
# a capture known to need it.
USE_GRID_FRAME_FALLBACK = False


def detect_grid(binary: np.ndarray, gray: Optional[np.ndarray] = None,
                temp: int = 480, arabic: bool = False) -> Optional[Tuple[np.ndarray, int, int]]:
    """
    Detects the printed Word Search grid frame (rejecting paper outer border,
    plain text pages, and blank surfaces).
    """
    if binary is None or binary.size == 0:
        return None

    def evaluate_quad(quad, mode: int):
        """Every gate a candidate must pass, unchanged, for one candidate and one threshold."""
        H, _ = homography(quad, temp, temp)
        if H is None:
            return None
        try:
            raw = warp_perspective(gray if gray is not None else binary, H, (temp, temp))
            w = apply_threshold(raw, mode) if gray is not None else raw
            w = remove_grid_lines(w)
        except cv2.error:
            return None
        nl = count_letters(w)
        if nl < (16 if arabic else 24):
            return None
        rows, cols, score, ink = estimate_size(w, lo=8, hi=16, n_letters=nl)
        if score < 0.34 or not (0.012 < ink < 0.68):
            return None
        # The estimate that passes every gate is the size, exactly as before. The projection
        # score alone can be wrong at close range, where the warp carries the page margin and
        # the estimate swallows it (a 15x16 reading of a printed 14x14 sheet). So when the
        # estimate is rejected, the neighbouring sizes get their turn, judged by the lattice
        # and by agreement with the letter count, and the strongest lattice wins. If no size
        # agrees, the candidate is rejected: no lock is the honest outcome.
        def try_size(r_: int, c_: int, tol: float):
            if not (8 <= r_ <= 16 and 8 <= c_ <= 16):
                return None
            if max(r_, c_) / float(max(min(r_, c_), 1)) > 2.0:
                return None
            ratio = abs(r_ * c_ - nl) / float(max(nl, 1))
            if ratio > tol:
                return None
            fill_ = grid_fill(w, r_, c_)
            if fill_ < 0.68:
                return None
            sup_ = lattice_support(w, r_, c_, arabic)
            if sup_ is None:
                return None
            return (fill_, sup_, ratio)

        tol = 0.60 if arabic else 0.45
        first = try_size(rows, cols, tol)
        if first is not None:
            fill, support, _ = first
            return (0.50 * score + 0.25 * fill + 0.25 * support, rows, cols)

        best = None
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                r_, c_ = rows + dr, cols + dc
                got = try_size(r_, c_, tol)
                if got is None:
                    continue
                key = (got[1], -got[2])
                if best is None or key > best[0]:
                    best = (key, r_, c_, got[0], got[1])
        if best is None:
            return None
        _, rows, cols, fill, support = best
        return (0.50 * score + 0.25 * fill + 0.25 * support, rows, cols)

    def scan(mode: int):
        """Every candidate that clears the gates, then the largest of the near-best ones.

        The score alone prefers whichever quadrilateral best explains the ink, and at close
        range that is a quad covering part of the grid and part of the page around it. The
        grid's own printed border encloses every letter, so among candidates that clear the
        same gates and score within 10% of the best, the largest is the grid. A quad that
        merely looks like a quadrilateral never reaches this comparison: it has to pass the
        lattice test first.
        """
        accepted = []
        for quad in quad_candidates(binary, gray):
            r = evaluate_quad(quad, mode)
            if r is None:
                continue
            accepted.append((r[0], quad, r[1], r[2]))
        if not accepted:
            return None
        top = max(a[0] for a in accepted)
        near = [a for a in accepted if a[0] >= 0.90 * top]
        return max(near, key=lambda a: abs(cv2.contourArea(np.float32(a[1]).reshape(-1, 1, 2))))

    best = scan(1)
    if best is None:
        # Adaptive thresholding shreds the glyphs on a cast page or a low-contrast one. Same
        # frame, same quads, the other threshold: a second measurement of the same scene,
        # not a branch on the kind of light. Only consulted when the shipping mode yields
        # nothing, so a clip that already locks cannot move.
        best = scan(0)
    if best is None and USE_GRID_FRAME_FALLBACK:
        # A camera can crop the page: the paper runs off the frame, so no closed page
        # quadrilateral exists in any view and the search above has nothing to weigh. The
        # grid's own ruled rectangle is still inside the frame. Every candidate from it must
        # pass the identical gate sequence and the lattice test, so a crop does not lower
        # the bar; it only adds where the candidate comes from.
        #
        # Measured win count: 0 of 194 sampled frames of the 720p close-approach clip and 0 of
        # the 14 photographs. It is also the expensive half of a failed detection (it runs on
        # exactly the frames where nothing is found, and it re-walks the frame looking for
        # ruled rectangles). So it is off by default: set USE_GRID_FRAME_FALLBACK to True for
        # a capture that is known to need it.
        for mode in (1, 0):
            for quad in grid_frame_candidates(gray):
                r = evaluate_quad(quad, mode)
                if r is None:
                    continue
                if best is None or r[0] > best[0]:
                    best = (r[0], quad, r[1], r[2])
    if best is None:
        return None

    _, quad, rows, cols = best
    if gray is not None:
        try:
            ref = cv2.cornerSubPix(
                gray, quad.reshape(-1, 1, 2), (5, 5), (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01),
            ).reshape(4, 2)
            if is_valid_quad(ref, min_area=80.0, min_side=14.0):
                quad = order_corners(ref)
        except cv2.error:
            pass
    return quad, rows, cols


def _clusters1d(v: List[float], gap: float) -> Tuple[List[float], List[int]]:
    order = np.sort(np.asarray(v, np.float32))
    groups = [[float(order[0])]]
    for t in order[1:]:
        if float(t) - groups[-1][-1] <= gap:
            groups[-1].append(float(t))
        else:
            groups.append([float(t)])
    return [float(np.mean(g)) for g in groups], [len(g) for g in groups]


def refine_grid(frame: np.ndarray, quad: np.ndarray, enhancer: Optional["ImageEnhancer"] = None,
                temp: int = 640) -> Optional[Tuple[np.ndarray, int, int]]:
    """Refines grid corners & exact (R, C) via centroid clustering inside illumination-normalized warp."""
    H, Hinv = homography(quad, temp, temp)
    if H is None:
        return None
    warp = warp_perspective(frame, H, (temp, temp), flags=cv2.INTER_LINEAR)
    gray = enhancer.enhance_warped_canvas(warp, temp / 12.0) if enhancer is not None else to_gray(warp)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    b = remove_grid_lines(apply_threshold(gray, 1))
    m = max(4, int(0.02 * temp))
    b[:m, :] = 0
    b[-m:, :] = 0
    b[:, :m] = 0
    b[:, -m:] = 0

    n, _, stats, cent = connected_components(b, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < 10 or w > 0.32 * temp or h > 0.32 * temp:
            continue
        if not (0.12 <= w / float(max(h, 1)) <= 6.5):
            continue
        comps.append((cent[i], w, h, a))
    if len(comps) < 20:
        return None

    areas = np.array([c[3] for c in comps], np.float32)
    ref_a = float(np.percentile(areas, 70))
    bodies = [c for c in comps if c[3] >= 0.30 * max(ref_a, 1.0)]
    if len(bodies) < 20:
        bodies = comps

    mh = float(np.median([c[2] for c in bodies]))
    mw = float(np.median([c[1] for c in bodies]))
    letters = [c for c in bodies if 0.45 * mh <= c[2] <= 2.1 * mh and 0.25 * mw <= c[1] <= 3.2 * mw]
    if len(letters) < 20:
        return None

    rowc, rown = _clusters1d([c[0][1] for c in letters], 0.65 * mh)
    colc, coln = _clusters1d([c[0][0] for c in letters], 0.65 * mw)
    R, C = len(rowc), len(colc)
    if not (8 <= R <= 16 and 8 <= C <= 16):
        return None
    dr, dc = np.diff(rowc), np.diff(colc)
    if len(dr) == 0 or len(dc) == 0:
        return None
    if dr.std() > 0.35 * dr.mean() or dc.std() > 0.35 * dc.mean():
        return None
    if sum(1 for k in rown if k >= 0.45 * C) < 0.55 * R:
        return None
    if len(letters) < 0.45 * R * C:
        return None

    cy, cx = float(dr.mean()), float(dc.mean())
    sub = np.float32([
        [colc[0] - cx / 2.0, rowc[0] - cy / 2.0],
        [colc[-1] + cx / 2.0, rowc[0] - cy / 2.0],
        [colc[-1] + cx / 2.0, rowc[-1] + cy / 2.0],
        [colc[0] - cx / 2.0, rowc[-1] + cy / 2.0],
    ])
    newquad = cv2.perspectiveTransform(sub.reshape(-1, 1, 2), Hinv).reshape(4, 2)
    if not is_valid_quad(newquad, min_area=160.0, min_side=16.0):
        return None
    # Cell centers inform size; preserve the measured black-frame corners for AR.
    return np.asarray(quad, dtype=np.float32), R, C


@dataclass


class Grid:
    corners: np.ndarray
    H: np.ndarray
    Hinv: np.ndarray
    rows: int
    cols: int
    cell: int
    neighbor_map: Dict[Tuple[int, int], List[Tuple[int, int]]] = field(init=False)

    def __post_init__(self):
        self.neighbor_map = {}
        for r in range(self.rows):
            for c in range(self.cols):
                nbrs = []
                for dr, dc in DIRS_EN:
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < self.rows and 0 <= cc < self.cols:
                        nbrs.append((rr, cc))
                self.neighbor_map[(r, c)] = nbrs

    @property
    def size(self) -> Tuple[int, int]:
        return (self.cols * self.cell, self.rows * self.cell)

    def approx_source_cell_px(self) -> float:
        w_side = 0.5 * (np.linalg.norm(self.corners[1] - self.corners[0]) +
                        np.linalg.norm(self.corners[2] - self.corners[3]))
        h_side = 0.5 * (np.linalg.norm(self.corners[3] - self.corners[0]) +
                        np.linalg.norm(self.corners[2] - self.corners[1]))
        return float(min(w_side / max(self.cols, 1), h_side / max(self.rows, 1)))

    def center(self, r: int, c: int) -> np.ndarray:
        p = np.float32([[[(c + 0.5) * self.cell, (r + 0.5) * self.cell]]])
        return cv2.perspectiveTransform(p, self.Hinv).reshape(2)

    def neighbors(self, r: int, c: int) -> List[Tuple[int, int]]:
        return self.neighbor_map.get((r, c), [])

    def build_cell_map(self) -> Dict[Tuple[int, int], dict]:
        cmap = {}
        pts = np.float32([
            [(c + 0.5) * self.cell, (r + 0.5) * self.cell]
            for r in range(self.rows) for c in range(self.cols)
        ]).reshape(-1, 1, 2)
        img_pts = cv2.perspectiveTransform(pts, self.Hinv).reshape(-1, 2)
        idx = 0
        for r in range(self.rows):
            for c in range(self.cols):
                cmap[(r, c)] = {
                    "row": r,
                    "col": c,
                    "center": (float(img_pts[idx, 0]), float(img_pts[idx, 1])),
                    "neighbors": self.neighbor_map[(r, c)],
                }
                idx += 1
        return cmap


def build_grid(base_quad: np.ndarray, rows: int, cols: int, cell: int, rot: int = 0) -> Grid:
    c = np.roll(np.asarray(base_quad, np.float32), -rot, axis=0)
    r, k = (rows, cols) if rot % 2 == 0 else (cols, rows)
    H, Hinv = homography(c, k * cell, r * cell)
    if H is None:
        raise ValueError("Singular homography")
    return Grid(c, H, Hinv, r, k, cell)


def warp_canvas(frame: np.ndarray, g: Grid) -> np.ndarray:
    # Linear is the warp the pipeline uses. A distant paper carries only a few source
    # pixels per cell, so it is resampled with cubic instead; that rule is unchanged.
    flags = cv2.INTER_CUBIC if g.approx_source_cell_px() < 28.0 else cv2.INTER_LINEAR
    return warp_perspective(frame, g.H, g.size, flags=flags)
