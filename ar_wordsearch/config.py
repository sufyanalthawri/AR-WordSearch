
import cv2

# ============================== Mode Lists & Constants ==============================

F_NAMES = ["None", "Gaussian", "Median", "Bilateral"]
# Named indices. The live path used to pass the literal 2 for Gaussian; after the list
# was cut to the brief's filters that literal would have meant Median, so every call site
# now names the filter instead of counting its position.
FILTER_NONE = 0
FILTER_GAUSSIAN = 1
FILTER_MEDIAN = 2
FILTER_BILATERAL = 3
T_NAMES = ["Otsu", "Adaptive"]
E_NAMES = ["None", "Sobel", "Canny"]
M_NAMES = ["None", "Erode", "Dilate", "Open", "Close", "Skel"]
TR_NAMES = ["Hybrid-LK", "ORB", "SIFT", "Harris-LK"]
INP_NAMES = ["None", "Telea", "NS"]
ENH_NAMES = ["Off", "Auto", "Strong"]

# Shadow strengths for the T1 threshold comparison: from mild to nearly black.
SHADOW_SWEEP = (0.30, 0.45, 0.62, 0.75, 0.85, 0.92, 0.97)

DEF_WORDS_EN = "words.txt"
DEF_WORDS_AR = "words_ar.txt"
AUTO_WORDS_EN = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "EDGE", "BLUR", "MATCH"]
AUTO_WORDS_AR = ["قلم", "شمس", "قمر", "نور", "بيت", "باب", "علم", "كتاب"]

ARABIC_28 = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
ENGLISH_26 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

ARABIC_FAMILIES = {
    "ب": "بتثني", "ت": "بتثني", "ث": "بتثني", "ن": "بتثني", "ي": "بتثني",
    "ج": "جحخ", "ح": "جحخ", "خ": "جحخ",
    "د": "دذ", "ذ": "دذ",
    "ر": "رز", "ز": "رز",
    "س": "سش", "ش": "سش",
    "ص": "صض", "ض": "صض",
    "ط": "طظ", "ظ": "طظ",
    "ع": "عغ", "غ": "عغ",
    "ف": "فق", "ق": "فق",
}

DIRS_EN = [(0, 1), (1, 0), (1, 1), (1, -1), (0, -1), (-1, 0), (-1, -1), (-1, 1)]
DIRS_AR = [(0, -1), (-1, 0), (-1, -1), (-1, 1), (0, 1), (1, 0), (1, -1), (1, 1)]

PALETTE = [
    (60, 70, 230), (225, 130, 40), (60, 180, 75), (40, 190, 225),
    (205, 65, 200), (50, 175, 155), (185, 65, 145), (50, 125, 195),
    (95, 95, 225), (30, 205, 205), (160, 160, 55), (60, 210, 150),
    (210, 70, 150), (110, 120, 250), (245, 110, 100),
]

PATCH = 48
# A swap probe must persist this many frames before it hides confirmed results.
SWAP_HIDE_FRAMES = 8
SWAP_HIDE_MAX = 24
CV_FONTS = [
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
]
FONT_FILES_EN = [
    "arial.ttf", "arialbd.ttf", "calibri.ttf", "calibrib.ttf",
    "segoeui.ttf", "segoeuib.ttf", "verdana.ttf", "verdanab.ttf",
    "tahoma.ttf", "tahomabd.ttf", "trebuc.ttf", "trebucbd.ttf",
    "georgia.ttf", "georgiab.ttf", "times.ttf", "timesbd.ttf",
    "cour.ttf", "courbd.ttf", "consola.ttf", "consolab.ttf",
    "DejaVuSans.ttf", "DejaVuSans-Bold.ttf",
    "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf",
]
FONT_FILES_AR = [
    "arial.ttf", "arialbd.ttf", "tahoma.ttf", "tahomabd.ttf",
    "segoeui.ttf", "segoeuib.ttf", "DejaVuSans.ttf", "DejaVuSans-Bold.ttf",
    "times.ttf", "timesbd.ttf", "NotoSansArabic-Regular.ttf", "NotoNaskhArabic-Regular.ttf", "NotoKufiArabic-Regular.ttf", "NotoNaskhArabic-Bold.ttf",
]

EXPECTED_HOLES = {"A": 1, "B": 2, "D": 1, "O": 1, "P": 1, "Q": 1, "R": 1}


