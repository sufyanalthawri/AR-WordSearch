
# ─────────────────────────────────────────────────────────────────────────────
#  📦  الاستيرادات
# ─────────────────────────────────────────────────────────────────────────────
import logging                                    # للسجلّات (بدل print)
from dataclasses import dataclass                 # لتعريف Hit
from functools import lru_cache                   # للتخزين المؤقت التلقائي
from typing import Dict, List, NamedTuple, Optional, Tuple

import cv2                                        # معالجة الصور
import numpy as np                                # المصفوفات

from .config import (
    ARABIC_28,           # قائمة الحروف العربية الـ28
    ARABIC_FAMILIES,     # مجموعات الحروف المتشابهة (بتثني، جحخ، ...)
    DIRS_AR,             # الاتجاهات العربية (16 اتجاه)
    DIRS_EN,             # الاتجاهات الإنجليزية (8 اتجاهات)
    ENGLISH_26,          # حروف إنجليزية A-Z
    EXPECTED_HOLES,      # عدد الفتحات المتوقّع لكل حرف
    PATCH,               # حجم القناع المُوحَّد (مثلاً 32 أو 64)
    CV_FONTS,            # خطوط OpenCV Hershey
    FONT_FILES_EN,       # ملفات خطوط إنجليزية (TrueType)
    FONT_FILES_AR,       # ملفات خطوط عربية (غير مستخدم هنا)
)
from .utils import (
    morphology,          # عمليات مورفولوجية (فتح/إغلاق/تآكل)
    ncc_scores,          # (غير مستخدم هنا، قد يكون للـ B2)
    to_gray,             # (غير مستخدم هنا)
    connected_components,# تحليل المكوّنات المتصلة → (n, labels, stats, centroids)
    warp_perspective,    # (غير مستخدم هنا)
)
from .t1_pipeline import apply_threshold           # عتبة ثنائية (0/2 أوضاع)
from .b1_arabic import (
    get_arabic_font,            # الخط العربي الافتراضي
    _find_font,                 # البحث عن خط بالاسم
    draw_arabic_centered,       # رسم حرف عربي مُوسَّط
    normalize_arabic_text,      # (غير مستخدم هنا)
    AR_FONT_PREFERENCE,         # أسماء خطوط عربية مُفضَّلة
    _has_arabic_glyphs,         # فحص دعم العربية في خط
    HAS_ARABIC,                 # هل مكتبات/خطوط العربية متاحة؟
    HAS_PIL,                    # هل PIL متاحة؟
    Image, ImageDraw, ImageFont,# استيراد شرطي (None إن لم تكن متاحة)
)

# ─────────────────────────────────────────────────────────────────────────────
#  📝  سجلّ خاص بهذا الملف
# ─────────────────────────────────────────────────────────────────────────────
_log = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════════════
#  §1  Hit  +  الأدوات الأساسية
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class Hit:
    """
    📌 نتيجة العثور على كلمة داخل الشبكة.

    Attributes
    ----------
    word      : الكلمة المُكتشفة (مثل "CAT" أو "كتاب")
    start     : نقطة البداية (صف، عمود)
    direction : متجه الاتجاه، مثل (0,1)=يمين، (1,0)=أسفل، (1,1)=قطري
    cells     : كل الخلايا التي تشغلها الكلمة بالترتيب
    doubtful  : True إذا كانت المطابقة مشكوك فيها (من search_tolerant)
    bent      : True إذا كان مسار الكلمة منحنياً (من B2 Free-path)
    """
    word: str
    start: Tuple[int, int]
    direction: Tuple[int, int]
    cells: List[Tuple[int, int]]
    doubtful: bool = False
    bent: bool = False


def normalize_mask(mask: np.ndarray, size: int = PATCH) -> Tuple[Optional[np.ndarray], float]:
    """
    📌 توحيد القناع إلى حجم ثابت size×size مع توسيطه.

    📥 المُدخل:
       • mask : مصفوفة ثنائية (أي حجم)
       • size : الحجم المستهدف (افتراضي = PATCH)

    📤 المُخرج:
       • (resized, aspect)
         - resized : قناع size×size من نوع float32 (قيم 0.0/1.0) — أو None إن فشل
         - aspect  : نسبة العرض/الارتفاع الأصلية (w/h) — تُستخدَم في التفريق

    🔑 الخطوات:
       1) إيجاد البكسلات الفعّالة (non-zero)
       2) رفض الأقنعة الصغيرة (< 4 بكسلات)
       3) قصّ bounding box
       4) توسيط في مربّع بحشوة 15%
       5) إعادة تحجيم بـ INTER_AREA (الأفضل للتصغير)
       6) عتبة 0.35 (متساهلة) لإعادة الثنائية

    💡 لماذا العتبة 0.35 وليس 0.5؟
       لأن INTER_AREA يُنتج قيماً وسطية، والعتبة المتساهلة تحافظ على
       الحواف الرفيعة التي قد تختفي لو استخدمنا 0.5.
    """
    # ① إيجاد البكسلات غير الصفرية
    ys, xs = np.nonzero(mask)
    if len(xs) < 4:
        # قناع فارغ أو صغير جداً → فشل
        return None, 1.0

    # ② قصّ bounding box (أصغر مستطيل يحتوي كل البكسلات)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape

    # ③ نسبة الأبعاد (تُرجَع للاستخدام في التفريق)
    aspect = float(w) / float(max(h, 1))     # max(h,1) حماية من القسمة على صفر

    # ④ حساب حجم المربع الحاوي (أطول بُعد × 1.15 للحشوة)
    s = max(4, int(max(h, w) * 1.15))

    # ⑤ إنشاء لوحة مربعة فارغة (uint8)
    pad = np.zeros((s, s), np.uint8)

    # ⑥ حساب إزاحة التوسيط
    y0, x0 = (s - h) // 2, (s - w) // 2

    # ⑦ لصق القناع مُوسَّطاً + تحويله لثنائي
    pad[y0:y0 + h, x0:x0 + w] = (crop > 0).astype(np.uint8)

    # ⑧ إعادة التحجيم ثم إعادة الثنائية (عتبة 0.35 متساهلة)
    resized = (cv2.resize(pad, (size, size),
                          interpolation=cv2.INTER_AREA) > 0.35).astype(np.float32)

    return resized, aspect


def to_vector(m: np.ndarray) -> np.ndarray:
    """
    📌 تحويل قناع إلى متجه مُطبَّع للمقارنة (cosine similarity).

    📥 المُدخل: m — قناع (عادةً size×size، float32 أو uint8)
    📤 المُخرج: متجه 1D طوله size*size، مُطبَّع L2، متوسطه ≈ 0

    🔑 الخطوات:
       1) GaussianBlur → تنعيم الحواف (متانة ضد الانزياح)
       2) ravel() → تسطيح إلى متجه 1D
       3) إزالة المتوسط (تركيز على الشكل لا الكثافة)
       4) تطبيع L2 (طول = 1 → الضرب النقطي = cosine similarity)

    💡 لماذا الضرب النقطي = cosine بعد التطبيع؟
       cos(θ) = (a·b) / (|a||b|) = a·b  (لأن |a|=|b|=1)
       النتيجة: +1 متطابقان، 0 لا علاقة، -1 متعاكسان.
    """
    # ① تنعيم لتنعيم الحواف الحادّة
    soft = cv2.GaussianBlur(m, (5, 5), 1.1)

    # ② تسطيح + تحويل float32
    x = soft.ravel().astype(np.float32)

    # ③ إزالة المتوسط (mean subtraction)
    x = x - x.mean()

    # ④ حساب القاعدة L2 + تطبيع (مع حماية من الصفر)
    n = float(np.linalg.norm(x))
    return x / n if n > 1e-6 else x


def extract_english_features(mask: np.ndarray, aspect: float) -> dict:
    """
    📌 استخراج سمات شكلية للحروف الإنجليزية (تُستخدَم في التفريق).

    📥 المُدخل:
       • mask   : قناع الحرف (size×size)
       • aspect : نسبة الأبعاد (من normalize_mask)

    📤 المُخرج: قاموس فيه 5 سمات:
       • holes   : عدد الفتحات (O=1، B=2، C=0...)
       • aspect  : نسبة العرض/الارتفاع
       • br_ink  : كثافة الحبر في الزاوية السفلى اليمنى
       • mr_ink  : كثافة الحبر في الوسط يمين
       • bot_ink : كثافة الحبر في الشريط السفلي

    💡 لماذا هذه السمات؟
       • holes: يفرّق O/D/Q (1) عن C/L (0) عن B/8 (2)
       • aspect: يفرّق I (نحيف) عن W/M (عريض)
       • bot_ink: يفرّق Q (ذيل سفلي) عن O
       • br_ink: Q (ذيل في br) عن O
       • mr_ink: G/E (امتداد يمين) عن C
    """
    # ① تحويل القناع لثنائي صريح (uint8)
    mb = (mask > 0.5).astype(np.uint8)

    # ② استخراج الكنتورات مع التسلسل الهرمي
    #    RETR_CCOMP: مستويان (خارجي + فتحات داخلية)
    cnts, hier = cv2.findContours(mb, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    # ③ عدّ الفتحات: الكنتور الذي له أب (h[3] != -1) = فتحة
    holes = 0
    if hier is not None:
        for i, h in enumerate(hier[0]):
            if h[3] != -1 and cv2.contourArea(cnts[i]) >= 4.0:
                # h[3] = الأب (الكنتور الخارجي المحتوي)
                # area >= 4.0: فلترة الضوضاء
                holes += 1

    H, W = mb.shape

    # ④ حساب كثافات الحبر في مناطق محدّدة (نسب ثابتة)
    return {
        "holes": holes,
        "aspect": aspect,
        # br_ink: 60%..100% من الارتفاع × 55%..100% من العرض
        "br_ink": float(mb[int(0.60 * H):, int(0.55 * W):].mean()),
        # mr_ink: 42%..68% من الارتفاع × 55%..100% من العرض
        "mr_ink": float(mb[int(0.42 * H):int(0.68 * H), int(0.55 * W):].mean()),
        # bot_ink: 75%..100% من الارتفاع × كل العرض
        "bot_ink": float(mb[int(0.75 * H):, :].mean()),
    }


def _render_pil_char(ch: str, font) -> np.ndarray:
    """
    📌 رسم حرف إنجليزي واحد في صورة 96×96 مُوسَّط بدقة.

    📥 المُدخل:
       • ch   : الحرف (حرف واحد)
       • font : كائن خط (PIL ImageFont)

    📤 المُخرج: صورة ثنائية 96×96 (uint8, 0/1)

    🔑 الحيلة: التوسيط الدقيق
       bb = (x0, y0, x1, y1) هو مستطيل الحرف.
       - عرض الحرف = bb[2] - bb[0]
       - ارتفاع الحرف = bb[3] - bb[1]
       - الموضع المطلوب: 48 - عرض/2 - bb[0]
         (48 - عرض/2 هو المركز الأفقي، و -bb[0] تعويض إزاحة الحرف)

    💡 لماذا هذا مهم؟
       normalize_mask ستقصّ bounding box مرة أخرى — لكن التوسيط هنا
       يضمن أن قالب الحرف يبدأ من نفس الحالة كالأقنعة الحقيقية.
    """
    # ① صورة فارغة 96×96 رمادية (L = grayscale)
    img = Image.new("L", (96, 96), 0)
    d = ImageDraw.Draw(img)

    # ② قياس مستطيل الحرف عند الرسم في (0,0)
    bb = d.textbbox((0, 0), ch, font=font)

    # ③ رسم الحرف مُوسَّطاً في (48,48)
    d.text((48 - (bb[2] - bb[0]) / 2.0 - bb[0],
            48 - (bb[3] - bb[1]) / 2.0 - bb[1]), ch, font=font, fill=255)

    # ④ تحويل numpy + عتبة 120 (متساهلة للحفاظ على الحواف)
    return (np.array(img) > 120).astype(np.uint8)


# ═════════════════════════════════════════════════════════════════════════════
#  §2  مساعدات بناء البنوك (Template Bank Helpers)
# ═════════════════════════════════════════════════════════════════════════════

class TemplateBank(NamedTuple):
    """
    📌 بنك قوالب: مصفوفة متجهات + قائمة تسميات (بنفس الطول).

    📌 لماذا NamedTuple؟
       • bank.vectors و bank.labels أوضح من bank[0]/bank[1]
       • لا يمكن الخطأ في الترتيب
    """
    vectors: np.ndarray    # shape (N, D), float32 — كل صف = قالب
    labels: List[str]      # len = N — حرف لكل صف


def _empty_bank(dim: int) -> TemplateBank:
    """إنشاء بنك فارغ بأبعاد صحيحة (0 صفّ، dim عمود)."""
    return TemplateBank(np.zeros((0, dim), np.float32), [])


def _font_key(font) -> Tuple[str, str, str]:
    """
    📌 معرّف فريد للخط لمنع التكرار.

    💡 لماذا 3 مكوّنات؟
       getname() قد يُعيد نفس (family, style) لخطوط مختلفة فعلياً.
       نضيف path لتمييزها تماماً.
    """
    try:
        fam, style = font.getname()
    except Exception:
        fam, style = ("", "")
    return (fam, style, getattr(font, "path", ""))


def _extract_largest_component(binary: np.ndarray,
                               min_area: int = 4) -> Optional[np.ndarray]:
    """
    📌 استخراج أكبر مكوّن متصل من صورة ثنائية.

    📥 المُدخل:
       • binary   : صورة ثنائية (0/1 أو bool)
       • min_area : حدّ أدنى لمساحة المكوّن المقبول

    📤 المُخرج: قناع uint8 للمكوّن الأكبر، أو None

    🔑 في العربية:
       هذا يُزيل النقاط تلقائياً (لأنها مكوّنات منفصلة!) → يبقى جسم الحرف.

    ⚠️ لهذا السبب نحتاج dots_bank منفصل:
       body بلا نقاط لا يميّز ب/ت/ث، ج/ح/خ، إلخ.
    """
    # ① تحليل المكوّنات المتصلة (8-connectivity: يشمل القطري)
    n, lab, stats, _ = connected_components(binary, 8)
    if n <= 1:
        return None                     # لا يوجد أي بكسل أمامي

    # ② مساحات المكوّنات الأمامية (تخطّي 0 = الخلفية)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if areas.size == 0:
        return None

    # ③ إيجاد المكوّن الأكبر
    best = 1 + int(np.argmax(areas))    # +1 لتحويل الفهرس للترقيم الأصلي

    # ④ رفض إن كان أصغر من min_area
    if stats[best, cv2.CC_STAT_AREA] < min_area:
        return None

    # ⑤ إنتاج قناع المكوّن الأكبر
    return (lab == best).astype(np.uint8)


def _extract_dots_features(binary: np.ndarray,
                           body_mask: np.ndarray) -> np.ndarray:
    """
    📌 ترميز النقاط (كل ما ليس الجسم) في متجه 10D.

    📥 المُدخل:
       • binary    : الصورة الثنائية الكاملة
       • body_mask : قناع الجسم فقط (من _extract_largest_component)

    📤 المُخرج: متجه مُطبَّع L2 بطول 10:
       • [0]      عدد النقاط (بعد فلترة الضوضاء)
       • [1..9]   توزيعها على شبكة 3×3 (أعلى/وسط/أسفل × يسار/وسط/يمين)

    🔑 المفتاح للتمييز بين الحروف المتشابهة الجسم:
       ب/ت/ث | ج/ح/خ | د/ذ | ر/ز | س/ش | ص/ض | ط/ظ | ع/غ | ف/ق

    💡 لماذا شبكة 3×3 وليس أكثر؟
       • 3 مستويات (فوق/وسط/تحت) تكفي لتمييز معظم الحالات
       • أبعاد أقل = تمييز أفضل (تفادي curse of dimensionality)
       • النقاط في العربية عادةً موزّعة على هذه المستويات
    """
    # ① النقاط = كل ما هو أمامي (binary>0) وليس من الجسم
    dots = ((binary > 0) & (body_mask == 0)).astype(np.uint8)

    # ② تحليل مكوّنات النقاط
    n, _, stats, cents = connected_components(dots, 8)
    H, W = binary.shape

    grid = np.zeros(9, np.float32)      # 3×3 = 9 خلايا
    cnt = 0

    # ③ لكل نقطة مكتشفة
    for i in range(1, n):              # 0 = الخلفية
        if stats[i, cv2.CC_STAT_AREA] < 3:
            continue                    # تجاهل الضوضاء (< 3 بكسلات)

        cnt += 1
        cy = cents[i][1] / max(H, 1)    # مركز رأسي (0..1)
        cx = cents[i][0] / max(W, 1)    # مركز أفقي (0..1)

        # ④ تحويل الموقع لخلية 3×3
        gy = min(2, max(0, int(cy * 3)))    # 0=أعلى، 1=وسط، 2=أسفل
        gx = min(2, max(0, int(cx * 3)))    # 0=يسار، 1=وسط، 2=يمين

        grid[gy * 3 + gx] += 1.0

    # ⑤ بناء المتجه النهائي [عدد, 9 خلايا] ثم تطبيع L2
    vec = np.concatenate([[float(cnt)], grid]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else vec


def _build_one_template(ch: str, font, size: int):
    """
    📌 بناء قالب واحد لحرف عربي بخط وحجم محدّدين.

    📥 المُدخل:
       • ch   : الحرف العربي
       • font : كائن خط PIL
       • size : حجم الخط (33 أو 70)

    📤 المُخرج: (body_vec, full_vec, dots_vec)
       • body_vec : متجه الجسم (بلا نقاط) — dim = PATCH²
       • full_vec : متجه الحرف الكامل (مع النقاط) — dim = PATCH²
       • dots_vec : متجه خصائص النقاط — dim = 10

    ⚠️ أيٌّ منها قد يكون None:
       • فشل جزئي (body نجح، full فشل)
       • فشل تام (الثلاثة None — الخط لا يدعم الحرف)

    🔑 الخطوات:
       1) رسم الحرف في 112×112 (أكبر من PATCH للحصول على تفاصيل)
       2) تحويل numpy + عتبة 95 (متساهلة للحواف الناعمة)
       3) فحص فارغ (sum < 10 = لم يُرسم)
       4) استخراج body + dots
       5) استخراج full
       6) تطبيع كلٍّ ثم to_vector
    """
    # ① صورة 112×112 فارغة
    img = Image.new("L", (112, 112), 0)
    d = ImageDraw.Draw(img)

    # ② رسم الحرف مع معالجة أخطاء
    try:
        draw_arabic_centered(d, ch, 56, 56, font, color=255)
    except Exception as e:
        _log.warning("فشل رسم %r (size=%d): %s", ch, size, e)
        return None, None, None

    # ③ تحويل numpy + عتبة 95 (متساهلة، لأن الرسم ذو حواف ناعمة)
    b = (np.array(img) > 95).astype(np.uint8)

    # ④ فحص الفارغ (الخط قد لا يدعم الحرف)
    if int(b.sum()) < 10:
        return None, None, None

    body_vec = full_vec = dots_vec = None

    # ⑤ الجسم (بلا نقاط) + خصائص النقاط
    body = _extract_largest_component(b)
    if body is not None:
        mb, _ = normalize_mask(body)
        if mb is not None:
            body_vec = to_vector(mb)
            dots_vec = _extract_dots_features(b, body)

    # ⑥ الحرف كاملاً (مع النقاط)
    mf, _ = normalize_mask(b)
    if mf is not None:
        full_vec = to_vector(mf)

    return body_vec, full_vec, dots_vec


# ═════════════════════════════════════════════════════════════════════════════
#  §3  بناء البنوك الفعلية (Template Banks)
# ═════════════════════════════════════════════════════════════════════════════

_TBANK_EN: Optional[Tuple[np.ndarray, List[str]]] = None


def template_bank_en():
    """
    📌 بناء (أو إرجاع) بنك القوالب الإنجليزية.

    📤 المُخرج: (vectors, labels)
       • vectors : (N, PATCH²) float32
       • labels  : len = N

    🔑 المصدران:
       1) خطوط PIL TrueType (FONT_FILES_EN) — واقعية
       2) خطوط OpenCV Hershey (CV_FONTS) بسماكات 2/3/4 — متينة

    💡 لماذا التخزين المؤقت يدوي (global) وليس lru_cache؟
       لأنّ للدالة واجهة tuple بسيطة والبناء ليس بكلفة ضخمة
       (مقارنة بالعربية). يعمل بشكل جيّد.
    """
    global _TBANK_EN
    if _TBANK_EN is None:
        rows, labels = [], []

        # ① خطوط PIL TrueType
        if HAS_PIL:
            for name in FONT_FILES_EN:
                f = _find_font([name], 64)
                if f is None:
                    continue
                for ch in ENGLISH_26:
                    m, _ = normalize_mask(_render_pil_char(ch, f))
                    if m is not None:
                        rows.append(to_vector(m))
                        labels.append(ch)

        # ② خطوط OpenCV Hershey (ثلاث سماكات)
        for f in CV_FONTS:
            for thick in (2, 3, 4):
                for ch in ENGLISH_26:
                    img = np.zeros((96, 96), np.uint8)
                    (tw, th), _ = cv2.getTextSize(ch, f, 2.2, thick)
                    cv2.putText(img, ch,
                                ((96 - tw) // 2, (96 + th) // 2),
                                f, 2.2, 255, thick, cv2.LINE_AA)
                    m, _ = normalize_mask((img > 100).astype(np.uint8))
                    if m is not None:
                        rows.append(to_vector(m))
                        labels.append(ch)

        _TBANK_EN = (np.asarray(rows, np.float32), labels)
        _log.info("[BANK-EN] %d templates loaded.", len(labels))
    return _TBANK_EN


@lru_cache(maxsize=1)
def template_bank_arabic() -> Tuple[TemplateBank, TemplateBank, TemplateBank]:
    """
    📌 بناء (أو إرجاع من الكاش) بنك القوالب العربية.

    📤 المُخرج: (body_bank, full_bank, dots_bank)
       • body_bank : (N_body, PATCH²) — للأجسام فقط
       • full_bank : (N_full, PATCH²) — للحروف الكاملة (مع النقاط)
       • dots_bank : (N_dots, 10)     — لخصائص النقاط

    🔑 الاستراتيجية:
       لكل (حجم ∈ {33, 70}) × (كل خط متاح يدعم العربية) × (28 حرف):
          1) ارسم → قناع
          2) استخرج 3 تمثيلات
          3) طبّع كل تمثيل و خزّنه

    💡 التنوّع:
       • حجمان (33, 70): تفاصيل مختلفة
       • عدة خطوط: أنماط متنوعة
       • 28 حرفاً: القائمة الكاملة

    ⚠️ تنبيه حرج:
       تُعيد 3 عناصر! أي كود قديم يفكّها كـ 2 سينهار.
       • الصحيح:  body_bank, full_bank, dots_bank = template_bank_arabic()
       • للمسح:   template_bank_arabic.cache_clear()

    💡 لماذا 3 بنوك منفصلة؟
       • body/full: dim = PATCH² (مثلاً 1024)
       • dots:      dim = 10 (مختصر ومُتخصص)
       لو دمجناها في بنك واحد سيكون الحساب مُشوَّشاً.
    """
    # ① غياب دعم العربية → 3 بنوك فارغة
    if not HAS_ARABIC:
        return (
            _empty_bank(PATCH * PATCH),   # body
            _empty_bank(PATCH * PATCH),   # full
            _empty_bank(10),              # dots
        )

    body_vecs, body_lbls = [], []
    full_vecs, full_lbls = [], []
    dots_vecs, dots_lbls = [], []

    # ② حلقة الأحجام
    for size in (33, 70):

        # ③ بناء قائمة الخطوط لهذا الحجم (بدون تكرار)
        fonts = [get_arabic_font(size)]            # الخط الافتراضي
        seen = {_font_key(fonts[0])}

        for name in AR_FONT_PREFERENCE:
            f = _find_font([name], size)
            if f is None:
                continue
            k = _font_key(f)
            if _has_arabic_glyphs(f) and k not in seen:
                fonts.append(f)
                seen.add(k)

        # ④ لكل خط × لكل حرف: ابنِ القالب
        for font in fonts:
            for ch in ARABIC_28:
                bv, fv, dv = _build_one_template(ch, font, size)

                # إضافة مستقلة لكل بنك (الفشل الجزئي مسموح)
                if bv is not None:
                    body_vecs.append(bv)
                    body_lbls.append(ch)
                if fv is not None:
                    full_vecs.append(fv)
                    full_lbls.append(ch)
                if dv is not None:
                    dots_vecs.append(dv)
                    dots_lbls.append(ch)

    # ⑤ تحويل القوائم إلى TemplateBank
    body_bank = TemplateBank(
        np.asarray(body_vecs, np.float32) if body_vecs
        else np.zeros((0, PATCH * PATCH), np.float32),
        body_lbls,
    )
    full_bank = TemplateBank(
        np.asarray(full_vecs, np.float32) if full_vecs
        else np.zeros((0, PATCH * PATCH), np.float32),
        full_lbls,
    )
    dots_bank = TemplateBank(
        np.asarray(dots_vecs, np.float32) if dots_vecs
        else np.zeros((0, 10), np.float32),
        dots_lbls,
    )

    _log.info(
        "[BANK-AR] %d body + %d full + %d dots templates loaded.",
        len(body_lbls), len(full_lbls), len(dots_lbls),
    )
    return body_bank, full_bank, dots_bank


# ═════════════════════════════════════════════════════════════════════════════
#  §4  التقسيم والقراءة (Segmentation & Reading)
# ═════════════════════════════════════════════════════════════════════════════

def _aggregate_unique_topk(scores: np.ndarray, labels: List[str],
                           k: int = 5) -> List[Tuple[str, float]]:
    """
    📌 أفضل K حرف فريد (حرف واحد لكل تسمية).

    📥 المُدخل:
       • scores : مصفوفة درجات (N_templates,)
       • labels : تسمية لكل قالب
       • k      : عدد الحروف المطلوبة

    📤 المُخرج: [(حرف, أفضل درجة), ...] مرتّبة تنازلياً

    💡 لماذا؟
       البنك فيه عدة قوالب لنفس الحرف (خطوط/أحجام مختلفة).
       لو أخذنا topk بشكل ساذج قد نحصل على [('ب',0.9),('ب',0.85),('ب',0.8)]
       كلها 'ب'! الدالة تجمع الدرجات لكل حرف وتأخذ أفضل K حرف مختلف.
    """
    best_per_char: Dict[str, float] = {}

    for sc, ch in zip(scores, labels):
        val = float(sc)
        if ch not in best_per_char or val > best_per_char[ch]:
            best_per_char[ch] = val

    return sorted(best_per_char.items(),
                  key=lambda item: item[1], reverse=True)[:k]


def segment_cell_en(patch: np.ndarray,
                    thresh_mode: int = 0) -> Tuple[Optional[np.ndarray], float]:
    """
    📌 تقسيم خلية إنجليزية: قصّ الخلفية + استخراج الحرف + تطبيع.

    📥 المُدخل:
       • patch      : رقعة الصورة (خلية واحدة)
       • thresh_mode: وضع العتبة (0 أو 2)

    📤 المُخرج: (mask, aspect) أو (None, 1.0) عند الفشل

    🔑 الاستراتيجية:
       1) رفض المدخلات الصغيرة/الفارغة (std < 7 = خلية فارغة)
       2) GaussianBlur + apply_threshold
       3) فحص كمية الحبر (< 1% = فارغة)
       4) morphology close (إغلاق الثقوب الصغيرة)
       5) لكل مكوّن:
          - رفض الصغير (< 8 بكسلات)
          - رفض الإطارات (تلامس ≥ 2 حافة + حجم كبير)
          - رفض الخطوط الطويلة (aspect شاذ)
       6) أخذ أكبر مكوّن مقبول + تطبيع
    """
    # ① رفض المدخلات الفارغة/الصغيرة
    if patch is None or patch.size == 0 or min(patch.shape[:2]) < 6:
        return None, 1.0
    if float(patch.std()) < 7.0:                # تباين منخفض = خلية فارغة
        return None, 1.0

    # ② معالجة + عتبة
    patch = cv2.GaussianBlur(patch, (3, 3), 0)
    b = apply_threshold(patch, thresh_mode if thresh_mode in (0, 2) else 0)
    if (b > 0).mean() < 0.01:                   # أقل من 1% حبر = فارغة
        return None, 1.0

    # ③ إغلاق الفجوات الصغيرة
    b = morphology(b, 'close', np.ones((2, 2), np.uint8))

    # ④ تحليل المكوّنات
    n, lab, stats, _ = connected_components(b, 8)
    if n <= 1:
        return None, 1.0

    H, W = patch.shape
    best_i, best_a = None, 0

    # ⑤ اختيار أفضل مكوّن
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < 8:
            continue

        # ⑥ رفض الإطارات: تلامس ≥ 2 حافتين + كبير
        touches = int(x <= 1) + int(y <= 1) + int(x + w >= W - 1) + int(y + h >= H - 1)
        if touches >= 2 and (w > 0.72 * W or h > 0.72 * H):
            continue

        # ⑦ رفض الخطوط الطويلة (شبكة أفقية أو عمودية)
        if (w > 0.85 * W and h < 0.22 * H) or (h > 0.85 * H and w < 0.22 * W):
            continue

        if a > best_a:
            best_a, best_i = a, i

    if best_i is None:
        return None, 1.0

    # ⑧ تطبيع القناع وإرجاعه
    return normalize_mask((lab == best_i).astype(np.uint8))


def segment_cell_arabic(patch: np.ndarray, thresh_mode: int = 0
                        ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int, int]:
    """
    📌 تقسيم خلية عربية: الجسم + النقاط + عدّها.

    📥 المُدخل:
       • patch      : رقعة الصورة
       • thresh_mode: وضع العتبة

    📤 المُخرج: (body_mask, full_mask, above_count, below_count)
       • body_mask   : قناع الجسم فقط (بلا نقاط)
       • full_mask   : قناع الحرف كاملاً (مع النقاط)
       • above_count : عدد النقاط فوق الجسم
       • below_count : عدد النقاط تحت الجسم

    🔑 الفكرة الحاسمة — عدّ النقاط داخل "اللقمة":
       ────────────────────────────────────────────
       مشكلة: النقاط المتلامسة (ش، ث) تُصبح مكوّناً واحداً (blob).
       الحل:
       1) قدّر "حجم النقطة الواحدة":
            • أصغر نقطة في الخلية (إن توفّرت)
            • 29% من ارتفاع الجسم (نسبة ثابتة مقيسة)
            نأخذ الأصغر منهما
       2) لكل لقمة: عدد = حجمها / حجم النقطة الواحدة
       3) مقيّد بـ [1, 3] (أقصى ما تحمله حروف عربية)

       بدون هذا، ش تُقرأ س، وث تُقرأ ت!

    🔑 خطوات أخرى:
       • الجسم = أكبر مكوّن
       • النقاط = الباقي (مع فلترة: ≤ 42% من حجم الجسم، وقريب من الجسم)
       • استبعاد الإطارات والخطوط الطويلة (مثل الإنجليزية)
    """
    # ① رفض المدخلات الفارغة
    if patch is None or patch.size == 0 or min(patch.shape[:2]) < 8 or float(patch.std()) < 7.0:
        return None, None, 0, 0

    # ② معالجة + عتبة
    patch = cv2.GaussianBlur(patch, (3, 3), 0)
    b = apply_threshold(patch, thresh_mode if thresh_mode in (0, 2) else 0)

    # ③ تحليل المكوّنات
    n, lab, stats, _ = connected_components(b, 8)
    if n <= 1:
        return None, None, 0, 0

    H, W = patch.shape
    comps = []

    # ④ جمع المكوّنات مع رفض الإطارات/الخطوط
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < 2:
            continue
        if (x <= 1 and x + w >= W - 1 and w > 0.60 * W) or \
           (y <= 1 and y + h >= H - 1 and h > 0.60 * H):
            continue                            # إطار
        if (w > 0.82 * W and h < 0.22 * H) or (h > 0.82 * H and w < 0.22 * W):
            continue                            # خط شبكة
        comps.append((a, i, x, y, w, h))

    if not comps:
        return None, None, 0, 0

    # ⑤ الجسم = أكبر مكوّن
    comps.sort(key=lambda t: t[0], reverse=True)
    a_body, i_body, xb, yb, wb, hb = comps[0]
    body_cy, body_cx = yb + hb / 2.0, xb + wb / 2.0

    # ⑥ النقاط = مرشّحو الباقي
    dot_comps = []
    for a, i, x, y, w, h in comps[1:]:
        if a > 0.42 * a_body:
            continue                            # كبير جداً = ليس نقطة
        cy, cx = y + h / 2.0, x + w / 2.0
        if abs(cx - body_cx) > max(0.85 * wb, 0.45 * W) or \
           abs(cy - body_cy) > 0.85 * H:
            continue                            # بعيد جداً عن الجسم
        dot_comps.append((a, i, x, y, w, h, cy))

    # ⑦ تقدير "حجم النقطة الواحدة" لعدّ النقاط في اللقم
    single_dot = float(min(max(d[4], d[5]) for d in dot_comps)) if dot_comps else 0.0
    geo_dot = max(2.0, 0.29 * float(hb))            # 29% من ارتفاع الجسم
    unit_dot = min(single_dot, geo_dot) if single_dot > 0 else geo_dot

    above = below = 0
    keep_ids = [i_body]

    # ⑧ لكل لقمة: عدّ النقاط داخلها
    for a, i, x, y, w, h, cy in dot_comps:
        keep_ids.append(i)
        count_est = min(3, max(1, int(round(max(w, h) / max(unit_dot, 1.0)))))
        if cy < body_cy:
            above += count_est
        else:
            below += count_est

    # ⑨ بناء قناعَي body و full
    body_mask = (lab == i_body).astype(np.uint8)
    full_mask = np.zeros_like(b, dtype=np.uint8)
    for i in keep_ids:
        full_mask[lab == i] = 1

    # ⑩ تطبيع كلا القناعين
    mb, _ = normalize_mask(body_mask)
    mf, _ = normalize_mask(full_mask)

    return mb, mf, above, below


def read_canvas(cgray: np.ndarray, rows: int, cols: int, cell: int,
                arabic: bool = False, use_secondary_features: bool = True,
                thresh_mode: int = 0):
    """
    📌 قراءة كامل الشبكة (الدالة المركزية).

    📥 المُدخل:
       • cgray  : صورة رمادية للشبكة
       • rows   : عدد الصفوف
       • cols   : عدد الأعمدة
       • cell   : حجم الخلية بالبكسل
       • arabic : True للعربية، False للإنجليزية
       • use_secondary_features: هل نستخدم التفريق الثانوي؟
       • thresh_mode: وضع العتبة

    📤 المُخرج: (mat, conf, tops)
       • mat  : مصفوفة الأحرف [rows][cols]
       • conf : مصفوفة الثقة [rows][cols]
       • tops : أفضل 3 بدائل لكل خلية [rows][cols]

    🔑 التدفّق:
       ────────────
       1) تهيئة النتائج
       2) لكل خلية: قصّ patch + تقسيم + تحويل لمتجه
       3) مصفوفة الضرب: (N × D) @ (D × N_templates) — سريع
       4) تجميع أفضل K حرف فريد
       5) دمج body + full (70/30) — للعربية
       6) تفريق بسمات ثانوية (dots / holes+ink)
       7) حفظ في mat/conf/tops

    ⚠️ الإصلاح الحرج:
       ─────────────
       العربية: body_bank, full_bank, _ = template_bank_arabic()
                (3 عناصر وليس 2!)
    """
    # ① تهيئة النتائج
    mat = [["?"] * cols for _ in range(rows)]
    conf = [[0.0] * cols for _ in range(rows)]
    tops: List[List[List[Tuple[str, float]]]] = [
        [[] for _ in range(cols)] for _ in range(rows)
    ]

    # ② الهامش: نترك مسافة حول الخلية (12% عربية، 9% إنجليزية)
    margin = max(2, int(cell * (0.12 if arabic else 0.09)))

    # ═══════════════════════════ المسار العربي ═══════════════════════════
    if arabic:
        # فك البنك الثلاثي (الإصلاح الحرج!)
        body_bank, full_bank, _dots_bank = template_bank_arabic()
        T_body, lbl_body = body_bank.vectors, body_bank.labels
        T_full, lbl_full = full_bank.vectors, full_bank.labels

        if T_body.shape[0] == 0:
            return mat, conf, tops

        # جمع متجهات كل الخلايا
        body_vecs, full_vecs, dot_info, pos = [], [], [], []

        for r in range(rows):
            for c in range(cols):
                # قصّ رقعة الخلية مع الهامش
                patch = cgray[
                    r * cell + margin:(r + 1) * cell - margin,
                    c * cell + margin:(c + 1) * cell - margin
                ]

                # تقسيم الخلية العربية
                mb, mf, du, dd = segment_cell_arabic(patch, thresh_mode)
                if mb is None or mf is None:
                    continue

                # تحويل لمتجهات
                body_vecs.append(to_vector(mb))
                full_vecs.append(to_vector(mf))
                dot_info.append((du, dd))       # (فوق، تحت)
                pos.append((r, c))

        if body_vecs:
            # ⑥ مقارنة دفعة واحدة (سريع جداً)
            S_body = np.asarray(body_vecs, np.float32) @ T_body.T
            S_full = np.asarray(full_vecs, np.float32) @ T_full.T

            # ⑦ لكل خلية: دمج + تفريق
            for ip in range(len(pos)):
                r, c = pos[ip]

                # أفضل 6 أحرف من body، أفضل 10 من full
                top_body = _aggregate_unique_topk(S_body[ip], lbl_body, k=6)
                top_full = dict(_aggregate_unique_topk(S_full[ip], lbl_full, k=10))

                # دمج: 70% body + 30% full
                fused = sorted(
                    [(ch, 0.70 * sc + 0.30 * top_full.get(ch, sc))
                     for ch, sc in top_body],
                    key=lambda x: x[1], reverse=True,
                )

                # تفريق النقاط (ب/ت/ث...)
                du, dd = dot_info[ip]
                chosen = (disambiguate_arabic(fused[0][0], du, dd)
                          if use_secondary_features else fused[0][0])

                # درجة الحرف المختار (من fused أو top_full)
                chosen_sc = max(fused[0][1],
                                top_full.get(chosen, fused[0][1] * 0.95))

                # بناء قائمة مرتّبة: المختار أولاً
                ranked = [(chosen, float(np.clip(chosen_sc, 0.0, 1.0)))] + [
                    (ch, float(np.clip(sc, 0.0, 1.0)))
                    for ch, sc in fused if ch != chosen
                ]

                mat[r][c] = ranked[0][0]
                conf[r][c] = ranked[0][1]
                tops[r][c] = ranked[:3]

        return mat, conf, tops

    # ═══════════════════════════ المسار الإنجليزي ═══════════════════════════
    T, labels = template_bank_en()

    vecs, feats, pos = [], [], []
    for r in range(rows):
        for c in range(cols):
            patch = cgray[
                r * cell + margin:(r + 1) * cell - margin,
                c * cell + margin:(c + 1) * cell - margin
            ]
            mk, aspect = segment_cell_en(patch, thresh_mode)
            if mk is None:
                continue
            vecs.append(to_vector(mk))
            feats.append(extract_english_features(mk, aspect))
            pos.append((r, c))

    if not vecs:
        return mat, conf, tops

    # مقارنة دفعة واحدة
    S = np.asarray(vecs, np.float32) @ T.T

    for ip, row in enumerate(S):
        r, c = pos[ip]

        # أفضل 6 أحرف فريدة
        top_raw = _aggregate_unique_topk(row, labels, k=6)

        # هل النتيجتان متقاربتان؟ (فرق ≤ 0.10)
        ambiguous = len(top_raw) > 1 and top_raw[0][1] - top_raw[1][1] <= 0.10

        # استدعاء التفريق فقط عند التقارب
        top = (disambiguate_english(top_raw, feats[ip])
               if use_secondary_features and ambiguous
               else [(ch, float(np.clip(sc, 0.0, 1.0))) for ch, sc in top_raw])

        mat[r][c] = top[0][0]
        conf[r][c] = top[0][1]
        tops[r][c] = top[:3]

    return mat, conf, tops


# ═════════════════════════════════════════════════════════════════════════════
#  §5  البحث (Search)
# ═════════════════════════════════════════════════════════════════════════════

def search_exact(mat: List[List[str]], words: List[str],
                 arabic: bool = False) -> List[Hit]:
    """
    📌 بحث تام عن الكلمات (بلا أخطاء مسموحة).

    📥 المُدخل:
       • mat    : مصفوفة الأحرف
       • words  : قائمة الكلمات المطلوبة
       • arabic : True للعربية (16 اتجاه)، False للإنجليزية (8)

    📤 المُخرج: قائمة Hit

    🔑 الخطوات:
       لكل كلمة × لكل اتجاه × لكل خلية بداية:
          - فحص أن نهاية الكلمة داخل الشبكة
          - مطابقة حرف بحرف
          - منع التكرار (مع مراعاة الكلمات المتناظرة)

    💡 is_pal (الكلمات المتناظرة):
       "level" تُقرأ من اليمين واليسار نفسها.
       cells و cells[::-1] يمثّلان نفس المسار!
       نستخدم min() لمفتاح موحّد لمنع التكرار.
    """
    if not mat or not mat[0]:
        return []

    R, C = len(mat), len(mat[0])
    hits, seen = [], set()
    dirs = DIRS_AR if arabic else DIRS_EN

    for w in words:
        if not w:
            continue

        is_pal = (w == w[::-1])                # كلمة متناظرة؟

        for dr, dc in dirs:
            for r in range(R):
                for c in range(C):
                    # ① فحص أن نهاية الكلمة داخل الشبكة
                    er, ec = r + dr * (len(w) - 1), c + dc * (len(w) - 1)
                    if not (0 <= er < R and 0 <= ec < C):
                        continue

                    # ② بناء قائمة الخلايا
                    cells = [(r + dr * i, c + dc * i) for i in range(len(w))]

                    # ③ مطابقة تامة
                    if all(mat[rr][cc] == w[i] for i, (rr, cc) in enumerate(cells)):
                        # ④ مفتاح فريد (مع مراعاة التناظر)
                        key = (w, min(tuple(cells), tuple(cells[::-1]))
                               if is_pal else tuple(cells))

                        if key not in seen:
                            seen.add(key)
                            hits.append(Hit(w, cells[0], (dr, dc), cells))

    return hits


# ⚠️ تعليق الكود الأصلي:
# "A cell can be confidently wrong: a clear body with merged dots scores high
#  and is still the wrong letter. Measured on the 14 photographs: two printed
#  words recovered, character accuracy unchanged. Set to False to compare
#  against the strict gate."
#
# 📌 ترجمة الفكرة:
#    خلية بثقة عالية قد تكون خاطئة (جسم واضح + نقاط مدمجة = درجة عالية
#    لكن الحرف غلط). تفعيل هذا الخيار استعاد كلمتين مطبوعتين في اختبار
#    على 14 صورة دون تغيير دقة الأحرف.
ALLOW_CONFIDENT_SUBSTITUTION = True


def search_tolerant(mat: List[List[str]], conf: List[List[float]],
                    tops: List[List[List[Tuple[str, float]]]],
                    words: List[str], arabic: bool = False,
                    conf_thr: float = 0.72, min_cand_score: float = 0.45,
                    max_margin: float = 0.25) -> List[Hit]:
    """
    📌 بحث متسامح مع أخطاء قراءة بسيطة.

    📥 المُدخل:
       • mat          : مصفوفة الأحرف
       • conf         : مصفوفة الثقة
       • tops         : أفضل 3 بدائل لكل خلية
       • words        : الكلمات المطلوبة
       • arabic       : لغة
       • conf_thr     : عتبة الثقة المنخفضة (0.72)
       • min_cand_score: أدنى درجة للبديل (0.45)
       • max_margin   : أقصى فارق بين أعلى درجتين (0.25)

    📤 المُخرج: قائمة Hit مع doubtful=True

    🔑 الفكرة:
       عندما تختلف الخلية عن الحرف المطلوب:
       1) ابحث عن الحرف المطلوب في tops[rr][cc][1:3]
       2) البوّابة (gate) = شرطان:
          • إما الخلية منخفضة الثقة (conf < 0.72)، أو
          • ALLOW_CONFIDENT_SUBSTITUTION مفعَّل و cand_sc >= 0.55 وفرق ≤ 0.08
       3) البديل مقبول إذا:
          • البوّابة صحيحة
          • cand_sc >= min_cand_score (0.45)
          • فارق الدرجات ≤ cand_margin
       4) عدد الاستبدالات ≤ max_subs
       5) ≥ 1 استبدال (وإلا فهي مطابقة تامة، لا تهمنا هنا)

    💡 القواعد المتشددة للكلمات القصيرة:
       • max_subs = 2 إذا |w| ≥ 6، وإلا 1
       • cand_margin = 0.08 إذا |w| < 4، وإلا max_margin
       السبب: كلمة من 2-3 أحرف قد يكون استبدال فيها كارثياً.
    """
    if not mat or not mat[0]:
        return []

    R, C = len(mat), len(mat[0])
    hits, seen = [], set()
    dirs = DIRS_AR if arabic else DIRS_EN

    for w in words:
        if len(w) < 2:
            continue                            # كلمة أحرف واحدة: نتجاهلها

        # ① قواعد متشددة للكلمات القصيرة
        max_subs = 2 if len(w) >= 6 else 1
        cand_margin = min(max_margin, 0.08) if len(w) < 4 else max_margin

        is_pal = (w == w[::-1])

        for dr, dc in dirs:
            for r in range(R):
                for c in range(C):
                    # فحص الحدود
                    er, ec = r + dr * (len(w) - 1), c + dc * (len(w) - 1)
                    if not (0 <= er < R and 0 <= ec < C):
                        continue

                    subs = 0
                    ok = True
                    cells = []

                    # ② فحص حرف بحرف
                    for i in range(len(w)):
                        rr, cc = r + dr * i, c + dc * i
                        cells.append((rr, cc))

                        # مطابقة تامة → استمر
                        if mat[rr][cc] == w[i]:
                            continue

                        # ③ لا مطابقة → فكّر في الاستبدال
                        cands = tops[rr][cc][:3]
                        top1_sc = cands[0][1] if cands else 1.0
                        cand_sc = next((sc for ch, sc in cands[1:]
                                        if ch == w[i]), -1.0)

                        # ④ البوّابة: ثقة منخفضة أم لا؟
                        gate = conf[rr][cc] < conf_thr

                        # البديل الخطير: خلية بثقة عالية لكن قد تكون خاطئة
                        if not gate and ALLOW_CONFIDENT_SUBSTITUTION:
                            gate = cand_sc >= 0.55 and (top1_sc - cand_sc) <= 0.08

                        # ⑤ قبول الاستبدال
                        if (gate and cand_sc >= min_cand_score
                                and (top1_sc - cand_sc) <= cand_margin):
                            subs += 1
                            if subs > max_subs:
                                ok = False
                                break
                        else:
                            ok = False
                            break

                    # ⑥ قبول المطابقة إن نجحت
                    if ok and subs >= 1:
                        key = (w, min(tuple(cells), tuple(cells[::-1]))
                               if is_pal else tuple(cells))
                        if key not in seen:
                            seen.add(key)
                            hits.append(
                                Hit(w, cells[0], (dr, dc), cells, doubtful=True)
                            )

    return hits


def flag_weak_duplicate_paths(hits: List[Hit], voter: "Voter") -> List[Hit]:
    """
    📌 تعليم المسارات الضعيفة المكرّرة (بناءً على تصويت متعدد الإطارات).

    📥 المُدخل:
       • hits  : قائمة Hit (قد تحتوي مسارات متعددة لنفس الكلمة)
       • voter : كائن مُصوِّت من B2
                  • voter.reads : عدد القراءات المُجمَّعة
                  • voter.v     : قائمة قاموس {حرف: عدد الأصوات} لكل خلية
                  • voter.r, voter.c : أبعاد الشبكة

    📤 المُخرج: نفس القائمة مع doubtful=True للمسارات الضعيفة

    🔑 المنطق:
       1) إذا < 3 قراءات → لا تصويت كافٍ
       2) جمّع الـ Hits حسب الكلمة
       3) لكل خلية: دعم = عدد أصوات الحرف / مجموع الأصوات
       4) لكل Hit: أدنى دعم في كل خلاياه
       5) في كل مجموعة (كلمة):
          • floor = أعلى "أدنى دعم" (المسار الأقوى)
          • إذا hit.support < 0.50 و floor >= 0.56 و floor - support >= 0.10
            → المسار ضعيف → doubtful=True
    """
    if voter.reads < 3:
        return hits

    # ① تجميع الـ hits حسب الكلمة
    grouped: Dict[str, List[Tuple[Hit, float]]] = {}

    for h in hits:
        support = []
        for glyph, (r, c) in zip(h.word, h.cells):
            votes = voter.v[r * voter.c + c]
            total = sum(votes.values())
            support.append(votes.get(glyph, 0.) / total if total else 0.)

        # أدنى دعم = أضعف خلية في الكلمة
        grouped.setdefault(h.word, []).append((h, min(support, default=0.)))

    # ② مقارنة المسارات في كل مجموعة
    for group in grouped.values():
        if len(group) <= 1:
            continue

        floor = max(support for _, support in group)

        for hit, support in group:
            if support < .50 and floor >= .56 and floor - support >= .10:
                hit.doubtful = True

    return hits


# ═════════════════════════════════════════════════════════════════════════════
#  §6  دوال التفريق (Disambiguators)
# ═════════════════════════════════════════════════════════════════════════════

def disambiguate_arabic(base_ch: str, up: int, down: int) -> str:
    """
    📌 تفريق الحروف العربية باستخدام عدد النقاط (فوق/تحت).

    📥 المُدخل:
       • base_ch : الحرف الأساسي (أفضل تطابق من البنك)
       • up      : عدد النقاط فوق الجسم
       • down    : عدد النقاط تحت الجسم

    📤 المُخرج: الحرف الصحيح

    🔑 الاستراتيجية:
       في العربية، مجموعات من الحروف تتشارك نفس الجسم وتختلف في النقاط:
       بتثني | جحخ | دذ | رز | سش | صض | طظ | عغ | فق

    💡 جدول القرار الأساسي:

       ┌──────────┬─────────────────────────┐
       │ بتثني    │ 1↓=ب, 2↓=ي, 1↑=ن, 2↑=ت, 3↑=ث │
       │ جحخ      │ 1↑=خ, 1↓=ج, 0=ح       │
       │ دذ       │ 1↑=ذ, 0=د              │
       │ رز       │ 1↑=ز, 0=ر              │
       │ سش       │ ≥2↑=ش, 0=س             │
       │ صض       │ 1↑=ض, 0=ص              │
       │ طظ       │ 1↑=ظ, 0=ط              │
       │ عغ       │ 1↑=غ, 0=ع              │
       │ فق       │ ≥2↑=ق, 0=ف             │
       └──────────┴─────────────────────────┘

    ⚠️ ملاحظة: هذا يعتمد كلياً على دقة (up, down) من segment_cell_arabic.
       لو فشل عدّ النقاط (لقمة ضخمة أو ضوضاء)، ستُنتج حرفاً خاطئاً.
    """
    fam = ARABIC_FAMILIES.get(base_ch, "")

    # ── العائلة الأكثر تعقيداً: ب/ت/ث/ن/ي ──
    if fam == "بتثني":
        if down >= 2:
            return "ي"                     # نقطتان تحت
        if down == 1:
            return "ب"                     # نقطة تحت
        if up >= 3:
            return "ث"                     # 3 فوق
        if up == 2:
            return "ت"                     # 2 فوق
        if up == 1:
            return "ن"                     # 1 فوق
        return base_ch

    # ── العائلات الأخرى ──
    if fam == "جحخ":
        return "خ" if up >= 1 else ("ج" if down >= 1 else "ح")
    if fam == "دذ":
        return "ذ" if up >= 1 else "د"
    if fam == "رز":
        return "ز" if up >= 1 else "ر"
    if fam == "سش":
        return "ش" if up >= 2 else "س"    # س/ش: العتبة 2 احتياطاً
    if fam == "صض":
        return "ض" if up >= 1 else "ص"
    if fam == "طظ":
        return "ظ" if up >= 1 else "ط"
    if fam == "عغ":
        return "غ" if up >= 1 else "ع"
    if fam == "فق":
        return "ق" if up >= 2 else "ف"

    return base_ch


def disambiguate_english(top: List[Tuple[str, float]],
                         feats: dict) -> List[Tuple[str, float]]:
    """
    📌 تفريق الحروف الإنجليزية بتعديل الدرجات وفق السمات.

    📥 المُدخل:
       • top   : [(حرف, درجة), ...] (أفضل 6)
       • feats : قاموس من extract_english_features

    📤 المُخرج: قائمة مرتّبة بدرجات معدّلة

    🔑 الاستراتيجية:
       1) لكل حرف في top: احسب bonus
       2) أضف bonus للدرجة الأصلية (مع clip إلى [0, 1])
       3) أعد الترتيب

    📌 قواعد الـ bonus:
       • كل الحروف: مكافأة/عقوبة حسب تطابق holes مع EXPECTED_HOLES
       • I:  نحيف (aspect < 0.48)
       • L:  قاعدة سفلية (bot_ink > 0.14)
       • Q:  ذيل سفلي-يمين (br_ink > 0.22)
       • O:  عقوبة عند ذيل سفلي (br_ink > 0.28) → لتجنّب خلط O بـ Q
       • G:  امتداد يميني (mr_ink > 0.22)
       • C:  عقوبة عند امتداد يميني (mr_ink > 0.26) → لتجنّب خلط C بـ G
       • E:  قاعدة سفلية (bot_ink > 0.18)
       • F:  عقوبة عند قاعدة سفلية (bot_ink > 0.22) → لتجنّب خلط F بـ E

    💡 الفارق عن disambiguate_arabic:
       • العربية: قرار قاطع (تُعيد حرفاً واحداً)
       • الإنجليزية: تعديل درجات (تُعيد قائمة مرتّبة)
       السبب: السمات لا تكفي لقرار قاطع، فنترك أفضلية المتجه تؤثّر.
    """
    holes, aspect = feats["holes"], feats["aspect"]
    br_ink, mr_ink, bot_ink = feats["br_ink"], feats["mr_ink"], feats["bot_ink"]

    adjusted = []

    for ch, sc in top:
        bonus = 0.0

        # ① مكافأة/عقوبة عامة حسب تطابق holes
        exp_h = EXPECTED_HOLES.get(ch, 0)
        if holes == exp_h:
            bonus += 0.045
        elif abs(holes - exp_h) >= 1:
            bonus -= 0.055

        # ② قواعد خاصة ببعض الحروف
        if ch == "I":
            bonus += 0.05 if aspect < 0.48 else -0.05
        elif ch == "L":
            bonus += 0.03 if aspect >= 0.45 and bot_ink > 0.14 else -0.03

        if ch == "Q" and br_ink > 0.22:
            bonus += 0.035
        elif ch == "O" and br_ink > 0.28:
            bonus -= 0.02

        if ch == "G" and mr_ink > 0.22:
            bonus += 0.03
        elif ch == "C" and mr_ink > 0.26:
            bonus -= 0.025

        if ch == "E" and bot_ink > 0.18:
            bonus += 0.025
        elif ch == "F" and bot_ink > 0.22:
            bonus -= 0.03

        adjusted.append((ch, float(np.clip(sc + bonus, 0.0, 1.0))))

    # ③ إعادة الترتيب
    adjusted.sort(key=lambda item: item[1], reverse=True)
    return adjusted