
from collections import Counter
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import PATCH
from .utils import warp_perspective, morphology, connected_components, to_gray, get_perspective_transform, find_homography
from .t2_grid import Grid, is_valid_quad, build_grid
from .t1_pipeline import ImageEnhancer, apply_threshold


from typing import Optional, Tuple
import cv2
import numpy as np



class HybridLKTracker:
    """
    Lucas-Kanade Optical Flow (Forward-Backward verified + RANSAC) with
    automatic ORB Large-Shift Recovery.

    Improvements over v1:
      - Cached BFMatchers (no per-call allocation)
      - Top-N ORB matches before RANSAC (speed)
      - Grid-based inlier coverage (more robust than convex hull)
      - ORB fallback also tried when quad becomes invalid after LK
      - Automatic point top-up when active points fall low
      - Explicit input validation
      - Tunable thresholds as attributes
    """

    # ──────────────────────────────────────────────────────── __init__
    def __init__(self):
        # الحالة
        self.prev: Optional[np.ndarray] = None       # الإطار الرمادي السابق
        self.pts: Optional[np.ndarray] = None        # نقاط التتبّع (N×2)
        self.quad: Optional[np.ndarray] = None       # الرباعية الحالية (4×2)
        self.since: int = 0                          # إطارات منذ آخر init
        self.last_reproj: float = 0.0                # خطأ الإسقاط الأخير

        # كواشف/مطابِقات (مُخزَّنة — لا تُخصَّص في كل استدعاء)
        self.orb = cv2.ORB_create(nfeatures=600)
        self._bf_knn = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._bf_cc = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        # معاملات LK
        self.lk_params = dict(
            winSize=(31, 31), maxLevel=4,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

        # عتبات قابلة للضبط (كانت ثوابت في v1)
        self.min_pts = 12          # أقل من هذا → ORB fallback
        self.refill_below = 35     # أقل من هذا بعد step → validate + topup
        self.max_age = 25          # إطارات بدون re-init → validate
        self.fb_thr = 2.8          # عتبة خطأ FB (بكسل)
        self.min_reproj = 12.0     # عتبة خطأ الإسقاط الإجمالية
        self.grid_size = 4         # شبكة التغطية (4×4 = 16 خلية)

    # ──────────────────────────────────────────────────────── init
    def init(self, gray_small: np.ndarray, quad_small: np.ndarray):
        """تهيئة/إعادة تهيئة التتبّع على إطار ورباعية."""
        if gray_small is None or gray_small.size == 0 or quad_small is None:
            raise ValueError("init requires non-empty gray and quad")

        mask = np.zeros(gray_small.shape, np.uint8)
        cv2.fillConvexPoly(mask, quad_small.astype(np.int32), 255)
        p = cv2.goodFeaturesToTrack(gray_small, 280, 0.01, 7, mask=mask)

        self.prev = gray_small.copy()
        self.quad = quad_small.astype(np.float32).copy()
        self.pts = (p.reshape(-1, 2).astype(np.float32)
                    if p is not None else np.zeros((0, 2), np.float32))
        self.since = 0

    # ──────────────────────────────────────────────────────── helpers
    @staticmethod
    def _coverage(pts: np.ndarray, quad: np.ndarray, grid: int = 4) -> float:
        """
        نسبة خلايا الشبكة (بإحداثيات الرباعية المُطبَّعة) التي تحتوي ≥1 نقطة.

        💡 لماذا أفضل من convexHull؟
           convexHull يملأ بين النقاط — نقاط على خطّافين في الزوايا تعطي
           مساحة كبيرة زوراً. الشبكة تقيس التوزيع الفعلي.
        """
        if len(pts) == 0:
            return 0.0

        unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        H, _ = cv2.findHomography(quad.astype(np.float32), unit)
        if H is None:
            return 0.0

        p = cv2.perspectiveTransform(
            pts.reshape(-1, 1, 2).astype(np.float32), H
        ).reshape(-1, 2)

        inside = ((p[:, 0] >= 0) & (p[:, 0] < 1) &
                  (p[:, 1] >= 0) & (p[:, 1] < 1))
        p = p[inside]
        if len(p) == 0:
            return 0.0

        gx = np.clip((p[:, 0] * grid).astype(int), 0, grid - 1)
        gy = np.clip((p[:, 1] * grid).astype(int), 0, grid - 1)
        occ = np.zeros((grid, grid), bool)
        occ[gy, gx] = True
        return float(occ.mean())

    def _topup_points(self, gray: np.ndarray, target: int = 280,
                      min_dist: float = 7.0):
        """
        إضافة مميزات جديدة داخل الرباعية الحالية دون التخلّص من القديمة.

        💡 الفكرة:
           النقاط القديمة هي "المُثبَتة" (تتبّعت بنجاح). الجديدة تُضاف
           للكثافة حتى لا نصل إلى min_pts في الإطار التالي.
        """
        if self.quad is None:
            return

        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, self.quad.astype(np.int32), 255)
        p = cv2.goodFeaturesToTrack(gray, target, 0.01, min_dist, mask=mask)
        if p is None:
            return

        new_pts = p.reshape(-1, 2).astype(np.float32)

        if self.pts is None or len(self.pts) == 0:
            self.pts = new_pts
            return

        # احتفظ بالنقاط القديمة أولاً، ثم أضف الجديدة البعيدة عنها
        existing = self.pts
        keep_new = []
        for pt in new_pts:
            # بعيدة ≥ min_dist عن كل النقاط الحالية؟
            if float(np.min(np.linalg.norm(existing - pt, axis=1))) >= min_dist:
                keep_new.append(pt)
            if len(existing) + len(keep_new) >= target:
                break

        if keep_new:
            self.pts = np.vstack([existing, np.array(keep_new, np.float32)])
        if len(self.pts) > target:
            self.pts = self.pts[:target]

    # ──────────────────────────────────────────────────────── ORB fallback
    def _orb_large_shift_fallback(self, gray_small: np.ndarray) -> Optional[np.ndarray]:
        """
        مسار احتياطي عند فشل LK: ORB + تحقق متبادل + RANSAC + فحوصات جودة.

        Returns
        -------
        Optional[np.ndarray]
            H (التحويل من الإطار السابق للحالي) عند النجاح، أو None.
            ملاحظة: عند النجاح، self.quad يكون مُحدَّثاً بالفعل (init جديد).
        """
        if self.prev is None or self.quad is None:
            return None

        # ① اكتشاف المميزات: السابق داخل الرباعية فقط، الحالي كامل الإطار
        mask = np.zeros(self.prev.shape, np.uint8)
        cv2.fillConvexPoly(mask, self.quad.astype(np.int32), 255)
        kp1, des1 = self.orb.detectAndCompute(self.prev, mask)
        kp2, des2 = self.orb.detectAndCompute(gray_small, None)

        if des1 is None or des2 is None or len(kp1) < 12 or len(kp2) < 12:
            return None

        # ② مطابقة: KNN (Lowe ratio) + cross-check
        fwd = self._bf_knn.knnMatch(des1, des2, k=2)
        reverse = self._bf_cc.match(des2, des1)
        rev = {m.queryIdx: m.trainIdx for m in reverse}

        matches = [pair[0] for pair in fwd
                   if len(pair) == 2
                   and pair[0].distance < 0.86 * pair[1].distance
                   and rev.get(pair[0].trainIdx) == pair[0].queryIdx]

        if len(matches) < 12:
            return None

        # ③ تحديد أفضل 120 مطابقة (تسريع RANSAC)
        matches.sort(key=lambda m: m.distance)
        matches = matches[:120]

        src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        # ④ RANSAC homography
        H, inl = find_homography(src, dst, 5.0)
        if H is None or inl is None or int(inl.sum()) < 10:
            return None

        im = inl.ravel().astype(bool)
        src_in = src[im].reshape(-1, 2)

        # ⑤ فحص التغطية الشبكية + نسبة الـ inliers
        cov = self._coverage(src_in, self.quad, grid=self.grid_size)
        if cov < 0.25 or float(im.sum()) / len(matches) < 0.42:
            return None

        # ⑥ خطأ الإسقاط (median لمتانة ضد الشواذّ)
        pr = cv2.perspectiveTransform(src_in.reshape(-1, 1, 2), H).reshape(-1, 2)
        err = float(np.median(np.linalg.norm(pr - dst[im].reshape(-1, 2), axis=1)))
        if err > 10.0:
            return None

        # ⑦ تحويل الرباعية + فحوصات الصلاحية
        new_q = cv2.perspectiveTransform(
            self.quad.reshape(-1, 1, 2), H
        ).reshape(4, 2)

        if not is_valid_quad(new_q, min_area=80.0, min_side=12.0,
                             frame_shape=gray_small.shape):
            return None

        area_ratio = cv2.contourArea(new_q) / max(cv2.contourArea(self.quad), 1.0)
        if not (0.50 <= area_ratio <= 2.0):
            return None

        # ⑧ النجاح: إعادة تهيئة كاملة على الرباعية الجديدة
        self.last_reproj = err
        self.init(gray_small, new_q)
        return H

    # ──────────────────────────────────────────────────────── step
    def step(self, gray_small: np.ndarray) -> Tuple[Optional[np.ndarray], str]:
        """
        تتبّع خطوة واحدة (إطار جديد).

        Returns
        -------
        (H, status)
          • H      : التحويل من الإطار السابق للحالي، أو None عند الفشل
          • status : "ok" | "validate" | "lost"
        """
        # ⓪ تحقق من المدخل
        if gray_small is None or gray_small.size == 0:
            return None, "lost"

        self.since += 1

        # ① فحص مبكر: لا تهيئة أو نقاط قليلة → ORB مباشرة
        if (self.prev is None or self.pts is None
                or len(self.pts) < self.min_pts):
            H_fb = self._orb_large_shift_fallback(gray_small)
            return (H_fb, "validate") if H_fb is not None else (None, "lost")

        # ② LK للأمام
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(
            self.prev, gray_small,
            self.pts.reshape(-1, 1, 2), None,
            **self.lk_params,
        )
        if nxt is None or st is None:
            H_fb = self._orb_large_shift_fallback(gray_small)
            return (H_fb, "validate") if H_fb is not None else (None, "lost")

        # ③ LK للخلف (للتحقق)
        back, stb, _ = cv2.calcOpticalFlowPyrLK(
            gray_small, self.prev, nxt, None,
            **self.lk_params,
        )
        if back is None or stb is None:
            H_fb = self._orb_large_shift_fallback(gray_small)
            return (H_fb, "validate") if H_fb is not None else (None, "lost")

        # ④ تصفية FB: نجاح الاتجاهين + خطأ رجوع صغير
        fb_err = np.linalg.norm(
            self.pts.reshape(-1, 2) - back.reshape(-1, 2), axis=1
        )
        good = (st.ravel() == 1) & (stb.ravel() == 1) & (fb_err < self.fb_thr)

        if int(good.sum()) < self.min_pts:
            H_fb = self._orb_large_shift_fallback(gray_small)
            return (H_fb, "validate") if H_fb is not None else (None, "lost")

        # ⑤ RANSAC homography من النقاط الجيدة
        p0 = self.pts[good].reshape(-1, 2)
        p1 = nxt[good].reshape(-1, 2)

        H, inl = find_homography(
            p0.reshape(-1, 1, 2).astype(np.float32),
            p1.reshape(-1, 1, 2).astype(np.float32),
            3.0,
        )
        if H is None or inl is None or int(inl.sum()) < 10:
            H_fb = self._orb_large_shift_fallback(gray_small)
            return (H_fb, "validate") if H_fb is not None else (None, "lost")

        # ⑥ خطأ الإسقاط الإجمالي
        im = inl.ravel().astype(bool)
        pr = cv2.perspectiveTransform(p0[im].reshape(-1, 1, 2), H).reshape(-1, 2)
        self.last_reproj = float(np.median(np.linalg.norm(pr - p1[im], axis=1)))

        if self.last_reproj > self.min_reproj:
            H_fb = self._orb_large_shift_fallback(gray_small)
            return (H_fb, "validate") if H_fb is not None else (None, "lost")

        # ⑦ تحديث الرباعية + فحص صلاحيتها
        #    (تحسين عن v1: عند فشل الرباعية، نجرّب ORB بدل "lost" فوري)
        if self.quad is not None:
            nq = cv2.perspectiveTransform(
                self.quad.reshape(-1, 1, 2), H
            ).reshape(4, 2)

            if not is_valid_quad(nq, min_area=60.0, min_side=12.0,
                                 frame_shape=gray_small.shape):
                H_fb = self._orb_large_shift_fallback(gray_small)
                return (H_fb, "validate") if H_fb is not None else (None, "lost")

            self.quad = nq

        # ⑧ تثبيت الحالة
        self.prev = gray_small.copy()
        self.pts = p1[im].astype(np.float32)

        # ⑨ إشارة الحالة + top-up استباقي
        n_pts = len(self.pts)

        if n_pts < self.min_pts:
            # حرج: أضف نقاطاً الآن
            self._topup_points(gray_small, target=280)
            return H, "validate"

        if n_pts < self.refill_below or self.since >= self.max_age:
            # استباقي: أعد الملء + تحقق
            self._topup_points(gray_small, target=280)
            return H, "validate"

        return H, "ok"



class ORBTracker:
    def __init__(self):
        self.since = 0
        self.last_reproj = 0.0
        self.orb = cv2.ORB_create(nfeatures=550)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.prev_kp = None
        self.prev_des = None

    def init(self, gray_small: np.ndarray, quad_small: np.ndarray):
        mask = np.zeros(gray_small.shape, np.uint8)
        cv2.fillConvexPoly(mask, quad_small.astype(np.int32), 255)
        self.prev_kp, self.prev_des = self.orb.detectAndCompute(gray_small, mask)
        self.since = 0

    def step(self, gray_small: np.ndarray) -> Tuple[Optional[np.ndarray], str]:
        self.since += 1
        kp, des = self.orb.detectAndCompute(gray_small, None)
        if self.prev_des is None or des is None or self.prev_kp is None:
            return None, "lost"
        matches = self.bf.match(self.prev_des, des)
        if len(matches) < 12:
            return None, "lost"
        src = np.float32([self.prev_kp[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst = np.float32([kp[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        H, inl = find_homography(src, dst, 4.0)
        if H is None or inl is None or int(inl.sum()) < 10:
            return None, "lost"
        im = inl.ravel().astype(bool)
        pr = cv2.perspectiveTransform(src[im], H).reshape(-1, 2)
        self.last_reproj = float(np.median(np.linalg.norm(pr - dst[im].reshape(-1, 2), axis=1)))
        if self.last_reproj > 12.0:
            return None, "lost"
        self.prev_kp, self.prev_des = kp, des
        return H, ("validate" if self.since >= 25 else "ok")


class SIFTTracker:
    def __init__(self):
        self.since = 0
        self.last_reproj = 0.0
        self.sift = cv2.SIFT_create() if hasattr(cv2, "SIFT_create") else None
        self.bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
        self.prev_kp = None
        self.prev_des = None

    def init(self, gray_small: np.ndarray, quad_small: np.ndarray):
        if self.sift is not None:
            self.prev_kp, self.prev_des = self.sift.detectAndCompute(gray_small, None)
        self.since = 0

    def step(self, gray_small: np.ndarray) -> Tuple[Optional[np.ndarray], str]:
        if self.sift is None:
            return None, "lost"
        self.since += 1
        kp, des = self.sift.detectAndCompute(gray_small, None)
        if self.prev_des is None or des is None or self.prev_kp is None:
            return None, "lost"
        matches = self.bf.match(self.prev_des, des)
        if len(matches) < 10:
            return None, "lost"
        src = np.float32([self.prev_kp[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst = np.float32([kp[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        H, inl = find_homography(src, dst, 4.0)
        if H is None or inl is None or int(inl.sum()) < 8:
            return None, "lost"
        im = inl.ravel().astype(bool)
        pr = cv2.perspectiveTransform(src[im], H).reshape(-1, 2)
        self.last_reproj = float(np.median(np.linalg.norm(pr - dst[im].reshape(-1, 2), axis=1)))
        if self.last_reproj > 12.0:
            return None, "lost"
        self.prev_kp, self.prev_des = kp, des
        return H, ("validate" if self.since >= 25 else "ok")


class HarrisTracker:
    def __init__(self):
        self.lk = HybridLKTracker()

    @property
    def last_reproj(self) -> float:
        return self.lk.last_reproj

    def init(self, gray_small: np.ndarray, quad_small: np.ndarray):
        mask = np.zeros(gray_small.shape, np.uint8)
        cv2.fillConvexPoly(mask, quad_small.astype(np.int32), 255)
        dst = cv2.cornerHarris(gray_small.astype(np.float32), 2, 3, 0.04)
        dst = morphology(dst, 'dilate', None)
        _, thr = cv2.threshold(dst, 0.01 * max(float(dst.max()), 1e-6), 255, 0)
        _, _, _, centroids = connected_components(thr.astype(np.uint8))
        H, W = mask.shape
        pts = [c for c in centroids[1:] if 0 <= int(c[1]) < H and 0 <= int(c[0]) < W and mask[int(c[1]), int(c[0])] > 0]
        self.lk.prev = gray_small.copy()
        self.lk.quad = quad_small.astype(np.float32).copy()
        self.lk.pts = np.array(pts, dtype=np.float32).reshape(-1, 2) if pts else np.zeros((0, 2), np.float32)
        self.lk.since = 0

    def step(self, gray_small: np.ndarray) -> Tuple[Optional[np.ndarray], str]:
        return self.lk.step(gray_small)


class Voter:
    """Confidence-weighted temporal voter with paper-replacement detection (T4)."""

    def __init__(self, r: int, c: int):
        self.r, self.c = r, c
        self.v = [Counter() for _ in range(r * c)]
        self.mat: Optional[List[List[str]]] = None
        self.reads = 0

    def mismatch_ratio(self, mat: List[List[str]], occl: Optional[np.ndarray], conf: List[List[float]]) -> float:
        if (self.mat is None or self.reads < 2 or len(mat) != self.r or len(mat[0]) != self.c):
            return 0.0
        diff = total = 0
        for r in range(self.r):
            for c in range(self.c):
                if occl is not None and occl[r, c]:
                    continue
                if self.mat[r][c] == "?" or mat[r][c] == "?" or conf[r][c] < 0.6:
                    continue
                total += 1
                if self.mat[r][c] != mat[r][c]:
                    diff += 1
        return (diff / float(total)) if total >= 12 else 0.0

    def add(self, mat: List[List[str]], occl: Optional[np.ndarray],
            conf: Optional[List[List[float]]] = None, weight: float = 1.0) -> bool:
        if occl is not None and np.shape(occl) != (self.r, self.c):
            occl = None
        self.reads += 1
        for r in range(self.r):
            for c in range(self.c):
                ch = mat[r][c]
                if ch == "?" or (occl is not None and occl[r, c]):
                    continue
                wgt = (max(0.1, float(conf[r][c])) if conf is not None else 1.0) * weight
                self.v[r * self.c + c][ch] += wgt
        return self.rebuild()

    def rebuild(self) -> bool:
        """Recompute the voted matrix from the current vote weights."""
        new = [
            [(self.v[r * self.c + c].most_common(1)[0][0] if self.v[r * self.c + c] else "?")
             for c in range(self.c)]
            for r in range(self.r)
        ]
        changed = (self.mat is None) or (new != self.mat)
        self.mat = new
        return changed


def detect_occlusion_canvas(warped_bgr: np.ndarray, ref_bgr: Optional[np.ndarray],
                            g: Grid, cell_thr: float = 0.12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Color-Safe Hand & Pen Occlusion Detection:
    - Applies white balance and estimates paper chromaticity in CIE-LAB so warm lighting
      or tinted paper is NEVER misclassified as skin or colored pen.
    - Combines paper-relative chromatic distance + YCrCb skin + drift-compensated LAB
      difference against clean reference canvas.
    """
    h, w = warped_bgr.shape[:2]
    small_shape = (max(1, w // 2), max(1, h // 2))
    reduced = cv2.resize(warped_bgr, small_shape, interpolation=cv2.INTER_AREA)
    wb = ImageEnhancer.white_balance(reduced, strength=0.40)
    lab = cv2.cvtColor(wb, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Estimate paper base chromaticity (a, b) from reference or bright pixels
    if ref_bgr is not None and ref_bgr.shape == warped_bgr.shape:
        reduced_ref = cv2.resize(ref_bgr, small_shape, interpolation=cv2.INTER_AREA)
        ref_wb = ImageEnhancer.white_balance(reduced_ref, strength=0.40)
        ref_lab = cv2.cvtColor(ref_wb, cv2.COLOR_BGR2LAB).astype(np.float32)
        paper_a = float(np.median(ref_lab[:, :, 1]))
        paper_b = float(np.median(ref_lab[:, :, 2]))
    else:
        ref_lab = None
        bright = lab[:, :, 0] > np.percentile(lab[:, :, 0], 60)
        paper_a = float(np.median(lab[:, :, 1][bright])) if np.any(bright) else 128.0
        paper_b = float(np.median(lab[:, :, 2][bright])) if np.any(bright) else 128.0

    chroma_dist = np.sqrt((lab[:, :, 1] - paper_a) ** 2 + (lab[:, :, 2] - paper_b) ** 2)

    # Skin mask gated by chromatic distance from paper
    ycrcb = cv2.cvtColor(wb, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    skin = ((cr > 133) & (cr < 180) & (cb > 77) & (cb < 130) & (chroma_dist > 12.0)).astype(np.uint8) * 255

    # Use current paper chroma as well as the historical baseline if the light has shifted.
    bright = lab[:, :, 0] > np.percentile(lab[::3, ::3, 0], 55)
    cur_a = np.median(lab[:, :, 1][bright]) if bright.any() else paper_a
    cur_b = np.median(lab[:, :, 2][bright]) if bright.any() else paper_b
    cur_diff = np.sqrt((lab[:, :, 1] - cur_a) ** 2 + (lab[:, :, 2] - cur_b) ** 2)
    colored_obj = ((cur_diff > 18.0) & (chroma_dist > 14.0)).astype(np.uint8) * 255
    mask = cv2.bitwise_or(skin, colored_obj)

    # Drift-compensated LAB difference against clean reference catches dark/gray/white objects
    if ref_lab is not None:
        dL = lab[:, :, 0] - ref_lab[:, :, 0]
        dL = dL - float(np.median(dL))  # Compensate uniform global brightness shift
        da = lab[:, :, 1] - ref_lab[:, :, 1]
        db = lab[:, :, 2] - ref_lab[:, :, 2]
        da -= float(np.median(da))
        db -= float(np.median(db))
        delta_e = np.sqrt(dL * dL + 1.5 * (da * da + db * db))
        # A thin pen may be much narrower than a hand. Preserve coherent color/light edges.
        dmask = ((delta_e > 27.0) | ((delta_e > 18.0) & (cur_diff > 12.0))).astype(np.uint8) * 255
        dmask = morphology(dmask, 'open', np.ones((3, 3), np.uint8))
        mask = cv2.bitwise_or(mask, dmask)

    mask = morphology(mask, 'open', np.ones((3, 3), np.uint8))
    mask = morphology(mask, 'close', np.ones((7, 7), np.uint8))
    # Discard isolated glyph-sized residuals, then add margin for camera-pixel interpolation.
    _, labels, stats, _ = connected_components(mask, 8)
    min_area = max(30, int(mask.size * .003))
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    mask = np.where(keep[labels], 255, 0).astype(np.uint8)
    mask = morphology(mask, 'dilate', np.ones((7, 7), np.uint8))

    # Safety guard: if >70% is flagged, it's a lighting flash/displacement, not partial occlusion
    if float((mask > 0).mean()) > 0.70:
        mask[:] = 0

    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    occl_cells = (
        mask[:g.rows * g.cell, :g.cols * g.cell]
        .reshape(g.rows, g.cell, g.cols, g.cell)
        .mean(axis=(1, 3)) / 255.0
    ) > cell_thr
    return mask, occl_cells
