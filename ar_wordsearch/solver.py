# -*- coding: utf-8 -*-
"""
    ar_wordsearch/
        __init__.py        package marker, version
        __main__.py        argparse and wiring only  ->  python -m ar_wordsearch
        app.py             the App state machine (SEARCH/LOCK/READ/TRACK)
        source.py          camera, video, image, folder and demo frame sources
        config.py          every constant, defined exactly once
        utils.py           shared helpers: scaling, image IO, PSNR, word lists, T6 routing
        t1_pipeline.py     T1: enhancement, filters, thresholds, edges, morphology
        t2_grid.py         T2: quads, homography, grid size, warp, grid rejection
        t3_reading.py      T3: cell segmentation, templates, exact and tolerant search
        t4_tracking.py     T4: optical flow, ORB/SIFT/Harris recovery, voter, occlusion
        t5_overlay.py      T5: overlay, projection, smoother, status bar, debug view
        b1_arabic.py       B1: Arabic glyph shaping, fonts, dot disambiguation helpers
        b2_freepath.py     B2: the Wasla free-path (bent word) search, --bent only
        t6_numpy.py        T6: the optional NumPy backend, --t6 only
        t6_compare.py      T6: the OpenCV vs NumPy comparison, --compare-t6
        evaluation.py      synthetic fixtures and the offline T1-T5/B1/B2 suite
        benchmark.py       the 720p sequence, labeled-image grading, held-out fonts
        comparisons.py     builds COMPARISONS.md from results/
        demo_recorder.py   the captioned demo video
        autotune.py        the startup Auto-Tuner, --autotune only

"""
#
import sys

try:
    import cv2
    import numpy as np
except ImportError as exc:
    raise SystemExit(f"OpenCV/NumPy could not load: {exc}. Install the requirements using the same Python interpreter.") from None

from .config import (  # noqa: F401  (re-exported)
    F_NAMES, FILTER_NONE, FILTER_GAUSSIAN, FILTER_MEDIAN, FILTER_BILATERAL, T_NAMES, E_NAMES,
    M_NAMES, TR_NAMES, INP_NAMES, ENH_NAMES, SHADOW_SWEEP, DEF_WORDS_EN, DEF_WORDS_AR,
    AUTO_WORDS_EN, AUTO_WORDS_AR, ARABIC_28, ENGLISH_26, ARABIC_FAMILIES, DIRS_EN, DIRS_AR,
    PALETTE, PATCH, SWAP_HIDE_FRAMES, SWAP_HIDE_MAX, CV_FONTS, FONT_FILES_EN, FONT_FILES_AR,
    EXPECTED_HOLES
)
from .utils import (  # noqa: F401  (re-exported)
    T6_ENABLED, to_gray, downscale, compute_psnr, read_image, write_image, t6_available,
    set_t6, backend_name, get_perspective_transform, find_homography, warp_perspective,
    morphology, connected_components, ncc_scores, validate_words, load_words
)
from .autotune import (  # noqa: F401  (re-exported)
    gen_configs, cfg_name, AutoTuner
)
from .t1_pipeline import (  # noqa: F401  (re-exported)
    compute_sharpness, add_motion_blur, add_synthetic_shadow, add_gaussian_noise, apply_filter,
    normalise_light, apply_threshold, apply_edges, apply_morph, apply_inpainting, make_binary,
    ImageEnhancer, StageTimer
)
from .t2_grid import (  # noqa: F401  (re-exported)
    order_corners, align_corners, homography, is_valid_quad, quad_candidates, count_letters,
    estimate_size, grid_fill, remove_grid_lines, lattice_support, grid_frame_candidates,
    detect_grid, refine_grid, Grid, build_grid, warp_canvas
)
from .t3_reading import (  # noqa: F401  (re-exported)
    Hit, normalize_mask, to_vector, extract_english_features, _TBANK_EN, _TBANK_AR_BODY,
    _TBANK_AR_FULL, template_bank_en, template_bank_arabic, segment_cell_en,
    segment_cell_arabic, read_canvas, search_exact, search_tolerant, flag_weak_duplicate_paths,
    disambiguate_arabic, disambiguate_english
)
from .t4_tracking import (  # noqa: F401  (re-exported)
    HybridLKTracker, ORBTracker, SIFTTracker, HarrisTracker, Voter, detect_occlusion_canvas
)
from .t5_overlay import (  # noqa: F401  (re-exported)
    Overlay, project_overlay, Smoother, draw_status_bar, PipelineView
)
from .b1_arabic import (  # noqa: F401  (re-exported)
    normalize_arabic_text, AR_FONT_PREFERENCE, get_arabic_font, draw_arabic_centered,
    put_arabic, arabic_text_width
)
from .b2_freepath import (  # noqa: F401  (re-exported)
    search_bent
)
from .t6_numpy import (  # noqa: F401  (re-exported)
    normalize_points, dlt_homography, apply_homography, ransac_homography, ncc_match, erode,
    dilate, opening, closing
)
from .t6_compare import (  # noqa: F401  (re-exported)
    TOLERANCES, run_comparison, format_table
)
from .source import (  # noqa: F401  (re-exported)
    VideoSource
)
from .app import (  # noqa: F401  (re-exported)
    App
)
from .evaluation import (  # noqa: F401  (re-exported)
    generate_synthetic_puzzle, warp_paper_to_scene, ProjectEvaluator
)
from .benchmark import (  # noqa: F401  (re-exported)
    WORDS, FIRST, SECOND, make_app, run_sequence, grade_manifest, run_holdout
)
from .comparisons import (  # noqa: F401  (re-exported)
    PACKAGE, SOURCES, read_csv, MEASUREMENT_MODULES, newest_code_mtime, check_sources, table,
    filters_table, thresholds_table, confusion_side_by_side, dot_tables, t6_table, bent_table,
    real_table, build, main
)
from .demo_recorder import (  # noqa: F401  (re-exported)
    CAPTION_H, caption, run_stage, record
)

from .b1_arabic import HAS_PIL, Image, ImageDraw, ImageFont  # noqa: F401  (re-exported)
from .__main__ import main  # noqa: F401  (re-exported: python -m ar_wordsearch.solver still works)


if __name__ == "__main__":
    main()
