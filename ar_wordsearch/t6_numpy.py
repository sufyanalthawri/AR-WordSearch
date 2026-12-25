

from __future__ import annotations

import numpy as np

__all__ = [
    "normalize_points", "dlt_homography", "ransac_homography", "apply_homography",
    "warp_perspective", "ncc_match", "ncc_scores",
    "erode", "dilate", "opening", "closing", "morphology",
    "connected_components",
]


# ============================== Homography: DLT + RANSAC ==============================

def normalize_points(pts: np.ndarray):
    """Hartley normalisation: centroid at the origin, mean distance sqrt(2).

    Returns the normalised points and the 3x3 similarity transform T such that
    ``p_norm = T @ p``.
    """
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    c = p.mean(axis=0)
    shifted = p - c
    mean_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))
    s = np.sqrt(2.0) / mean_dist if mean_dist > 1e-12 else 1.0
    T = np.array([[s, 0.0, -s * c[0]],
                  [0.0, s, -s * c[1]],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    return shifted * s, T


def dlt_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Direct Linear Transform on normalised coordinates.

    Works for the minimal 4-point case (same role as
    ``cv2.getPerspectiveTransform``) and for over-determined sets, where it
    returns the least-squares solution.  The result is scaled so that
    ``H[2, 2] == 1`` when that is numerically possible.
    """
    s = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    d = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if s.shape != d.shape or s.shape[0] < 4:
        raise ValueError("dlt_homography needs at least four point pairs of equal shape")
    sn, Ts = normalize_points(s)
    dn, Td = normalize_points(d)
    n = sn.shape[0]
    A = np.zeros((2 * n, 9), dtype=np.float64)
    x, y = sn[:, 0], sn[:, 1]
    u, v = dn[:, 0], dn[:, 1]
    A[0::2, 0] = -x
    A[0::2, 1] = -y
    A[0::2, 2] = -1.0
    A[0::2, 6] = u * x
    A[0::2, 7] = u * y
    A[0::2, 8] = u
    A[1::2, 3] = -x
    A[1::2, 4] = -y
    A[1::2, 5] = -1.0
    A[1::2, 6] = v * x
    A[1::2, 7] = v * y
    A[1::2, 8] = v
    # Smallest right singular vector of A = smallest eigenvector of A^T A.
    # (A 9x9 symmetric eigendecomposition; the normalised system keeps it well
    # conditioned, and it is far cheaper than a full SVD inside RANSAC.)
    w, V = np.linalg.eigh(A.T @ A)
    Hn = V[:, int(np.argmin(w))].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Project points with H (the role of ``cv2.perspectiveTransform``)."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    H = np.asarray(H, dtype=np.float64).reshape(3, 3)
    ones = np.ones((p.shape[0], 1), dtype=np.float64)
    q = (H @ np.hstack([p, ones]).T).T
    w = q[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, np.nan, w)
    return q[:, :2] / w


def _transfer_errors(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    proj = apply_homography(H, src)
    err = np.linalg.norm(proj - dst, axis=1)
    return np.where(np.isfinite(err), err, np.inf)


def ransac_homography(src: np.ndarray, dst: np.ndarray, thresh: float = 3.0,
                      max_iters: int = 2000, confidence: float = 0.995,
                      seed: int = 0):
    """Deterministic RANSAC + DLT refit (the role of ``cv2.findHomography(..., RANSAC)``).

    Returns ``(H, inlier_mask)`` with the same shapes OpenCV returns: H is 3x3
    float64 and the mask is ``(N, 1)`` uint8.  On failure ``(None, None)``.
    """
    s = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    d = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    n = s.shape[0]
    if s.shape != d.shape or n < 4:
        return None, None
    rng = np.random.default_rng(seed)
    best_mask = None
    best_err = np.inf
    best_count = 0
    iters = 0
    limit = int(max_iters)
    while iters < limit:
        iters += 1
        idx = rng.choice(n, 4, replace=False)
        try:
            H = dlt_homography(s[idx], d[idx])
        except (np.linalg.LinAlgError, ValueError):
            continue
        if not np.all(np.isfinite(H)) or abs(float(np.linalg.det(H))) < 1e-12:
            continue
        err = _transfer_errors(H, s, d)
        mask = err <= thresh
        count = int(mask.sum())
        if count > best_count:
            best_count = count
            best_mask = mask
            # Median error of the inliers breaks ties between equal-support models.
            best_err = float(np.median(err[mask])) if count else np.inf
            inlier_ratio = count / float(n)
            if inlier_ratio >= 0.999:
                break
            # Adaptive stopping: how many samples are needed for this support.
            p_good = inlier_ratio ** 4
            if p_good > 1e-12:
                need = np.log(1.0 - confidence) / np.log(max(1e-12, 1.0 - p_good))
                limit = int(min(max_iters, max(1, np.ceil(need))))
    if best_mask is None or best_count < 4:
        return None, None
    try:
        H = dlt_homography(s[best_mask], d[best_mask])
    except (np.linalg.LinAlgError, ValueError):
        return None, None
    if not np.all(np.isfinite(H)):
        return None, None
    # Recompute the mask with the refitted model.
    final = _transfer_errors(H, s, d) <= thresh
    if int(final.sum()) >= 4:
        try:
            H2 = dlt_homography(s[final], d[final])
            if np.all(np.isfinite(H2)):
                H, final = H2, _transfer_errors(H2, s, d) <= thresh
        except (np.linalg.LinAlgError, ValueError):
            pass
    return H, final.astype(np.uint8).reshape(-1, 1)


# ============================== Inverse warping (bilinear) ==============================

def _sample_bilinear(channel: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    h, w = channel.shape
    x0 = np.floor(sx)
    y0 = np.floor(sy)
    fx = sx - x0
    fy = sy - y0
    xi0 = x0.astype(np.int64)
    yi0 = y0.astype(np.int64)
    out = np.zeros(sx.shape, dtype=np.float64)
    for dy in (0, 1):
        yi = yi0 + dy
        wy = fy if dy else (1.0 - fy)
        y_ok = (yi >= 0) & (yi < h)
        yc = np.clip(yi, 0, h - 1)
        for dx in (0, 1):
            xi = xi0 + dx
            wx = fx if dx else (1.0 - fx)
            x_ok = (xi >= 0) & (xi < w)
            xc = np.clip(xi, 0, w - 1)
            wgt = wy * wx
            vals = channel[yc, xc]
            out += np.where(y_ok & x_ok, vals * wgt, 0.0)
    return out


def warp_perspective(img: np.ndarray, H: np.ndarray, dsize, interp: str = "linear",
                     border_value: float = 0.0) -> np.ndarray:
    """Inverse-mapped perspective warp, vectorised over the whole output grid.

    ``dsize`` is ``(width, height)`` like OpenCV.  ``interp`` accepts
    ``"linear"`` (bilinear, the T6 requirement) and ``"nearest"``; any other
    value falls back to bilinear.
    """
    src = np.asarray(img)
    squeeze = src.ndim == 2
    src3 = src[:, :, None] if squeeze else src
    h, w = src3.shape[:2]
    ow, oh = int(dsize[0]), int(dsize[1])
    if ow <= 0 or oh <= 0:
        raise ValueError("dsize must be positive")
    Hinv = np.linalg.inv(np.asarray(H, dtype=np.float64).reshape(3, 3))
    xs = np.arange(ow, dtype=np.float64)[None, :]
    ys = np.arange(oh, dtype=np.float64)[:, None]
    den = Hinv[2, 0] * xs + Hinv[2, 1] * ys + Hinv[2, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        sx = (Hinv[0, 0] * xs + Hinv[0, 1] * ys + Hinv[0, 2]) / den
        sy = (Hinv[1, 0] * xs + Hinv[1, 1] * ys + Hinv[1, 2]) / den
    sx = np.broadcast_to(sx, (oh, ow))
    sy = np.broadcast_to(sy, (oh, ow))
    bad = ~np.isfinite(sx) | ~np.isfinite(sy)
    sx = np.where(bad, -1.0, sx)
    sy = np.where(bad, -1.0, sy)
    out = np.empty((oh, ow, src3.shape[2]), dtype=np.float64)
    if str(interp).lower().startswith("near"):
        xi = np.floor(sx + 0.5).astype(np.int64)
        yi = np.floor(sy + 0.5).astype(np.int64)
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        xc = np.clip(xi, 0, w - 1)
        yc = np.clip(yi, 0, h - 1)
        for ch in range(src3.shape[2]):
            out[:, :, ch] = np.where(ok, src3[:, :, ch][yc, xc], float(border_value))
    else:
        for ch in range(src3.shape[2]):
            out[:, :, ch] = _sample_bilinear(src3[:, :, ch].astype(np.float64), sx, sy)
    if np.issubdtype(src.dtype, np.integer):
        info = np.iinfo(src.dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(src.dtype)[:, :, 0] if squeeze else out.astype(src.dtype)


# ============================== NCC template matching ==============================

def ncc_match(image: np.ndarray, templ: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation map, equal to ``cv2.matchTemplate(TM_CCOEFF_NORMED)``.

    Implemented with an integral image for the window sums and an FFT for the
    cross-correlation term, so the cost does not grow with the template area
    times the number of positions.
    """
    img = np.asarray(image, dtype=np.float64)
    tp = np.asarray(templ, dtype=np.float64)
    if img.ndim == 3:
        img = img.mean(axis=2)
    if tp.ndim == 3:
        tp = tp.mean(axis=2)
    th, tw = tp.shape
    ih, iw = img.shape
    if th > ih or tw > iw:
        raise ValueError("template is larger than the image")
    oh, ow = ih - th + 1, iw - tw + 1
    # Integral images: sum and sum of squares.
    ii = np.zeros((ih + 1, iw + 1), dtype=np.float64)
    ii[1:, 1:] = img.cumsum(axis=0).cumsum(axis=1)
    ii2 = np.zeros((ih + 1, iw + 1), dtype=np.float64)
    ii2[1:, 1:] = (img * img).cumsum(axis=0).cumsum(axis=1)

    def win(ii_):
        return (ii_[th:th + oh, tw:tw + ow] - ii_[0:oh, tw:tw + ow]
                - ii_[th:th + oh, 0:ow] + ii_[0:oh, 0:ow])

    n = float(th * tw)
    sum_i = win(ii)
    sum_i2 = win(ii2)
    # Cross-correlation via FFT (valid region only).
    fh, fw = ih + th - 1, iw + tw - 1
    fh = 1 << (fh - 1).bit_length()
    fw = 1 << (fw - 1).bit_length()
    F = np.fft.rfft2(img, (fh, fw))
    G = np.fft.rfft2(tp[::-1, ::-1], (fh, fw))
    corr_full = np.fft.irfft2(F * G, (fh, fw))
    corr = corr_full[th - 1:th - 1 + oh, tw - 1:tw - 1 + ow]

    t_mean = tp.mean()
    t_var = float(((tp - t_mean) ** 2).sum())
    num = corr - t_mean * sum_i
    var_i = sum_i2 - (sum_i * sum_i) / n
    var_i = np.maximum(var_i, 0.0)
    den = np.sqrt(var_i * t_var)
    out = np.zeros_like(num)
    good = den > 1e-12
    out[good] = num[good] / den[good]
    return out


def ncc_scores(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pairwise NCC between rows of two feature banks.

    ``to_vector`` in ``solver.py`` already zero-means and L2-normalises every
    glyph, so this is the same operation as the dot product the project uses,
    but stated as NCC so it can be compared with OpenCV's template matching.
    """
    a = np.asarray(A, dtype=np.float64)
    b = np.asarray(B, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    na = np.linalg.norm(a, axis=1, keepdims=True)
    nb = np.linalg.norm(b, axis=1, keepdims=True)
    na = np.where(na < 1e-12, 1.0, na)
    nb = np.where(nb < 1e-12, 1.0, nb)
    return (a / na) @ (b / nb).T


# ============================== Morphology ==============================

def _as_bool(img: np.ndarray) -> np.ndarray:
    return np.asarray(img) > 0


def _restore(mask: np.ndarray, ref: np.ndarray) -> np.ndarray:
    if np.issubdtype(ref.dtype, np.integer):
        return (mask.astype(ref.dtype) * np.iinfo(ref.dtype).max).astype(ref.dtype)
    return mask.astype(ref.dtype)


def _filter_axis(a: np.ndarray, k: int, axis: int, mode: str) -> np.ndarray:
    """1-D min/max over a window of ``k`` along ``axis``, OpenCV border rule.

    Erosion treats the outside as foreground (255) and dilation as background
    (0), which is exactly what ``cv2.erode``/``cv2.dilate`` do by default.
    """
    if k <= 1:
        return a
    left = k // 2
    right = k - 1 - left
    pad = [(0, 0), (0, 0)]
    pad[axis] = (left, right)
    fill = True if mode == "min" else False
    ap = np.pad(a, pad, constant_values=fill)
    out = None
    n = a.shape[axis]
    for i in range(k):
        sl = [slice(None), slice(None)]
        sl[axis] = slice(i, i + n)
        part = ap[tuple(sl)]
        if out is None:
            out = part.copy()
        elif mode == "min":
            out &= part
        else:
            out |= part
    return out


def _morph(img: np.ndarray, kernel: np.ndarray, mode: str) -> np.ndarray:
    a = _as_bool(img)
    k = np.asarray(kernel) > 0 if kernel is not None else np.ones((3, 3), bool)
    kh, kw = k.shape
    rect = bool(k.all())
    if rect:
        if kw > 1:
            a = _filter_axis(a, kw, 1, mode)
        if kh > 1:
            a = _filter_axis(a, kh, 0, mode)
    else:
        # General shape: OR/AND over the offsets that the kernel actually covers.
        oy, ox = kh // 2, kw // 2
        ap = np.pad(a, ((oy, kh - 1 - oy), (ox, kw - 1 - ox)),
                    constant_values=(True if mode == "min" else False))
        out = None
        for j in range(kh):
            for i in range(kw):
                if not k[j, i]:
                    continue
                part = ap[j:j + a.shape[0], i:i + a.shape[1]]
                if out is None:
                    out = part.copy()
                elif mode == "min":
                    out &= part
                else:
                    out |= part
        a = out if out is not None else np.zeros_like(a)
    return _restore(a, np.asarray(img))


def erode(img: np.ndarray, kernel=None) -> np.ndarray:
    return _morph(img, kernel, "min")


def dilate(img: np.ndarray, kernel=None) -> np.ndarray:
    return _morph(img, kernel, "max")


def morphology(img: np.ndarray, op: str, kernel=None) -> np.ndarray:
    """``op`` is one of ``erode``, ``dilate``, ``open``, ``close`` (case-insensitive)."""
    name = str(op).lower()
    if name in ("erode", "erosion", "min"):
        return erode(img, kernel)
    if name in ("dilate", "dilation", "max"):
        return dilate(img, kernel)
    if name in ("open", "opening"):
        return opening(img, kernel)
    if name in ("close", "closing"):
        return closing(img, kernel)
    raise ValueError(f"Unknown morphology op: {op}")


def opening(img: np.ndarray, kernel=None) -> np.ndarray:
    return dilate(erode(img, kernel), kernel)


def closing(img: np.ndarray, kernel=None) -> np.ndarray:
    return erode(dilate(img, kernel), kernel)


# ============================== Connected components ==============================

def _row_runs(mask: np.ndarray):
    """Return per-row runs as flat arrays (row, start, end_inclusive)."""
    h, w = mask.shape
    padded = np.zeros((h, w + 2), dtype=np.int8)
    padded[:, 1:w + 1] = mask
    diff = np.diff(padded, axis=1)
    sy, sx = np.nonzero(diff == 1)
    ey, ex = np.nonzero(diff == -1)
    # np.nonzero returns row-major order, so starts and ends pair up exactly.
    return sy.astype(np.int64), sx.astype(np.int64), (ex - 1).astype(np.int64)


def connected_components(binary: np.ndarray, connectivity: int = 8):
    """Label 8- or 4-connected components.

    Mirrors ``cv2.connectedComponentsWithStats``: returns
    ``(n, labels, stats, centroids)`` where ``labels`` is int32, ``stats`` is
    ``(n, 5)`` int32 with ``[left, top, width, height, area]`` and ``centroids``
    is ``(n, 2)`` float64.  Label 0 is the background, and components are
    numbered in raster order of their first pixel.
    """
    mask = _as_bool(binary)
    h, w = mask.shape
    rows, starts, ends = _row_runs(mask)
    m = rows.shape[0]
    labels = np.zeros((h, w), dtype=np.int32)
    if m == 0:
        stats = np.array([[0, 0, w, h, w * h]], dtype=np.int32)
        cents = np.array([[float(w - 1) / 2.0 if w else 0.0,
                           float(h - 1) / 2.0 if h else 0.0]], dtype=np.float64)
        return 1, labels, stats, cents

    parent = list(range(m))

    def find(i: int) -> int:
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    # Runs are grouped by row; index ranges per row.
    row_first = np.searchsorted(rows, np.arange(h + 1))
    slack = 1 if connectivity == 8 else 0
    for r in range(h - 1):
        i0, i1 = row_first[r], row_first[r + 1]
        j0, j1 = row_first[r + 1], row_first[r + 2]
        if i0 == i1 or j0 == j1:
            continue
        i = i0
        for j in range(j0, j1):
            s2, e2 = starts[j], ends[j]
            while i < i1 and ends[i] < s2 - slack:
                i += 1
            k = i
            while k < i1 and starts[k] <= e2 + slack:
                union(k, j)
                k += 1

    roots = np.array([find(i) for i in range(m)], dtype=np.int64)
    # Renumber in raster order of the first (topmost, leftmost) run of each root.
    order = np.lexsort((starts, rows, roots))
    new_label = np.full(m, -1, dtype=np.int32)
    next_label = 0
    seen = {}
    for idx in order:
        root = int(roots[idx])
        if root not in seen:
            next_label += 1
            seen[root] = next_label
        new_label[idx] = seen[root]

    # Paint the runs.
    for k in range(m):
        labels[rows[k], starts[k]:ends[k] + 1] = new_label[k]

    n = next_label + 1
    area = np.bincount(labels.ravel(), minlength=n).astype(np.int64)
    left = np.full(n, w, dtype=np.int64)
    top = np.full(n, h, dtype=np.int64)
    right = np.full(n, -1, dtype=np.int64)
    bottom = np.full(n, -1, dtype=np.int64)
    np.minimum.at(left, new_label, starts)
    np.maximum.at(right, new_label, ends)
    np.minimum.at(top, new_label, rows)
    np.maximum.at(bottom, new_label, rows)
    sumx = np.zeros(n, dtype=np.float64)
    sumy = np.zeros(n, dtype=np.float64)
    run_len = (ends - starts + 1).astype(np.float64)
    np.add.at(sumx, new_label, (starts + ends) * run_len / 2.0)
    np.add.at(sumy, new_label, rows * run_len)
    # Background row (label 0) follows OpenCV: full frame box, pixel-count area.
    left[0], top[0] = 0, 0
    right[0], bottom[0] = w - 1, h - 1
    if area[0] > 0:
        ys, xs = np.nonzero(labels == 0)
        sumx[0], sumy[0] = xs.sum(), ys.sum()
    stats = np.zeros((n, 5), dtype=np.int32)
    stats[:, 0] = left
    stats[:, 1] = top
    stats[:, 2] = right - left + 1
    stats[:, 3] = bottom - top + 1
    stats[:, 4] = area
    safe = np.maximum(area, 1).astype(np.float64)
    centroids = np.stack([sumx / safe, sumy / safe], axis=1)
    return n, labels, stats, centroids
