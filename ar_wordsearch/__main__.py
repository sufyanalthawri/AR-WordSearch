
import argparse
import json
import os
import re
import sys
from pathlib import Path

import cv2

from .app import App
from .b1_arabic import get_arabic_font
from .config import DEF_WORDS_AR, DEF_WORDS_EN
from .benchmark import grade_manifest
from .evaluation import ProjectEvaluator
from .utils import load_words, validate_words, set_t6


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    p = argparse.ArgumentParser(description="Real-Time AR Word Search Solver (Classical CV)")
    # default=None so the code can tell "no --source given" (the synthetic suite) from
    # "--source 0 given" (a live camera, which cannot be scored). Resolved to "0" below,
    # so every later line sees exactly the value it saw before.
    p.add_argument("--source", default=None, help="Camera index (0), video/image/folder path, or 'demo'")
    p.add_argument("--words", default=None, help="Words text file path, or 'auto'")
    p.add_argument("--words-text", default=None, help="Inline comma/space-separated words")
    p.add_argument("--arabic", action="store_true", help="Enable B1 Arabic two-step recognition")
    p.add_argument("--bent", action="store_true", help="Enable B2 Wasla free-path search")
    p.add_argument("--no-tolerant", action="store_true", help="Disable T3 tolerant search")
    p.add_argument("--enhance", type=int, choices=[0, 1, 2], default=1, help="Enhancement: 0=Off, 1=Auto, 2=Strong")
    p.add_argument("--loop", action="store_true", help="Loop video file or image folder")
    p.add_argument("--realtime", action="store_true", help="Pace video playback to source FPS")
    p.add_argument("--motion-blur", action="store_true", help="Inject artificial motion blur (T1 test)")
    p.add_argument("--blur-thr", type=float, default=0.0, help="Sharpness gate threshold")
    p.add_argument("--max-side", type=int, default=None, help="Downscale max side for detection/tracking")
    p.add_argument("--cell", type=int, default=None, help="Warped cell size in pixels (default: from --quality)")
    p.add_argument("--debug", action="store_true", help="Enable debug pipeline & settings")
    p.add_argument("--pipeline", action="store_true", help="Open pipeline visualization window")
    p.add_argument("--settings", action="store_true", help="Open interactive trackbars")
    p.add_argument("--autotune", action="store_true", help="Run the startup Auto-Tuner (off by default)")
    p.add_argument("--tune-time", type=float, default=140.0, help="Auto-Tuner duration (sec)")
    p.add_argument("--hold", type=float, default=1.0, help="LOST grace window (sec)")
    p.add_argument("--mirror", action="store_true", help="Mirror the input horizontally (T5: cameras that flip the image)")
    p.add_argument("--quality", choices=["speed", "balanced", "quality"], default="balanced")
    p.add_argument("--evaluate", action="store_true",
                   help="With a real --source (video/image/folder): measure that capture with --words/"
                        "--words-text and save the run under --output (results/runs + cumulative index). "
                        "Without --source: run the synthetic T1-T5/B1/B2 suite as before")
    p.add_argument("--eval-stride", type=int, default=1,
                   help="With --evaluate on a real source: process every Nth frame (default 1 = every frame)")
    p.add_argument("--grade-manifest", help="JSON with labeled captures and word file for offline scoring")
    p.add_argument("--output", default=None, help="Output directory (run_output for live/demo, results_new for evaluation)")
    p.add_argument("--no-window", action="store_true", help="Run without a desktop and save the final overlay and hits")
    p.add_argument("--frames", type=int, help="Optional frame limit (default: 60 with --no-window)")
    p.add_argument("--output-video", default=None,
                   help="Run headless and write the annotated frames to this video file (keeps source fps and size)")
    p.add_argument("--threads", type=int, default=2, help="OpenCV CPU threads (default: 2)")
    p.add_argument("--t6", dest="t6", action="store_true",
                   help="T6: route homography/warp/NCC/morphology/connected-components through the NumPy module")
    p.add_argument("--no-t6", dest="t6", action="store_false",
                   help="Keep every primitive on OpenCV (default, byte-for-byte the v16 path)")
    p.set_defaults(t6=False)
    p.add_argument("--compare-t6", action="store_true",
                   help="Run the same input through OpenCV and through T6, then write results/t6_comparison.{csv,json}")
    args = p.parse_args()
    source_given = args.source is not None
    if args.source is None:
        args.source = "0"
    if args.threads < 1:
        p.error("--threads must be at least one")
    if args.eval_stride < 1:
        p.error("--eval-stride must be at least one")
    cv2.setNumThreads(args.threads)
    set_t6(args.t6)
    if args.output_video:
        # Writing a video is a headless run: no window, no desktop requirement.
        args.no_window = True
    if args.output is None:
        args.output = ("results" if args.compare_t6 else
                       "results_new" if args.grade_manifest or args.evaluate else "run_output")
    if args.frames is not None and args.frames < 1:
        p.error("--frames must be positive")

    if args.grade_manifest:
        try:
            print(json.dumps(grade_manifest(args.grade_manifest, args.output), ensure_ascii=False, indent=2))
        except (ValueError, OSError, KeyError) as exc:
            p.error(str(exc))
        return
    if args.evaluate and source_given and str(args.source).isdigit():
        p.error("--evaluate on a live camera has no end to score. Record the clip first and pass it as "
                "--source, or drop --source to run the synthetic T1-T5/B1/B2 suite.")
    if args.evaluate and source_given:
        # --evaluate on a real capture: measure that capture with the supplied words and save
        # the run. Arabic and Latin take this same path; --arabic only switches the recognition.
        if args.words is not None and args.words_text is not None:
            p.error("use --words or --words-text, not both")
        if args.words is None and args.words_text is None:
            p.error("--evaluate on a real source needs the sheet's word list: "
                    "pass --words-text \"word1 word2 ...\" or --words path/to/words.txt")
        q_side, q_cell = {"speed": (540, 48), "balanced": (640, 56), "quality": (800, 72)}[args.quality]
        args.max_side = q_side if args.max_side is None else args.max_side
        args.cell = q_cell if args.cell is None else args.cell
        if not 320 <= args.max_side <= 1920 or not 32 <= args.cell <= 112:
            p.error("--max-side must be 320–1920 and --cell must be 32–112")
        try:
            if args.arabic:
                get_arabic_font(20)
            if args.words_text is not None:
                parts = [w for w in re.split(r"[,،\s]+", args.words_text) if w]
                words = validate_words(parts, args.arabic)
            else:
                auto = str(args.words).lower() == "auto"
                path = args.words if not auto else (DEF_WORDS_AR if args.arabic else DEF_WORDS_EN)
                words = load_words(path, arabic=args.arabic, auto=auto)
        except (OSError, ValueError) as exc:
            p.error(str(exc))
        from .evaluate_video import evaluate_video
        try:
            record = evaluate_video(args.source, words, args, args.output,
                                    stride=args.eval_stride, frame_limit=args.frames)
        except (OSError, ValueError, cv2.error) as exc:
            p.error(str(exc))
        res = record.get("result") or {}
        w = res.get("words") or {}
        g = res.get("grid") or {}
        print(json.dumps({
            "run_id": record["run_id"],
            "saved_to": record["artifacts"]["run_file"],
            "source": record["source"]["path"],
            "language": record["language"],
            "words_found": w.get("found_count"),
            "words_total": w.get("total"),
            "words": w.get("found"),
            "words_announced": (None if w.get("found_count") is None
                                else w["found_count"] + len(w.get("found_doubtful") or [])),
            "doubtful": w.get("found_doubtful"),
            "missing": w.get("missing"),
            "grid": "%sx%s" % (g.get("rows"), g.get("cols")) if g.get("rows") else None,
            "lock_pct": g.get("lock_pct"),
            "frames_processed": (res.get("frames") or {}).get("processed"),
            "best_frame": (res.get("best_frame") or {}).get("index"),
            "index_csv": str(Path(args.output) / "evaluation_index.csv"),
            "error": record.get("error"),
        }, ensure_ascii=False, indent=2))
        return
    if args.evaluate:
        summary = ProjectEvaluator(args.output).run_all()
        print(json.dumps({
            "t3_en_accuracy_pct": summary["t3_confusion_and_search"]["acc_with_pct"],
            "t3_en_raw_template_pct": summary["t3_confusion_and_search"]["acc_no_pct"],
            "t4_min_cell_px": summary["t4_robustness"]["min_cell_px"],
            "t4_max_tilt_deg": summary["t4_robustness"]["max_tilt_deg"],
            "t4_warm_shadow_acc_pct": summary["t4_robustness"]["warm_shadow_acc_pct"],
            "b1_arabic_acc_pct": summary["b1_arabic"].get("arabic_acc_pct", "N/A"),
            "b2_bent_16x16_ms": summary["b2_bent_wasla"]["search_time_ms"],
            "synthetic_snapshots_generated": summary["snapshots_generated"],
            "synthetic_sequence_median_processing_fps": summary["end_to_end_sequence"]["median_processing_fps"],
        }, ensure_ascii=False, indent=2))
        return

    q_side, q_cell = {"speed": (540, 48), "balanced": (640, 56), "quality": (800, 72)}[args.quality]
    args.max_side = q_side if args.max_side is None else args.max_side
    args.cell = q_cell if args.cell is None else args.cell
    if not 320 <= args.max_side <= 1920 or not 32 <= args.cell <= 112:
        p.error("--max-side must be 320–1920 and --cell must be 32–112")

    if args.words is not None and args.words_text is not None:
        p.error("use --words or --words-text, not both")
    if args.no_window and (args.settings or args.pipeline or args.debug):
        p.error("--settings, --pipeline and --debug need a desktop window")
    try:
        if args.arabic:
            get_arabic_font(20)
        if args.source.lower() == "demo" and args.words is None and args.words_text is None:
            words = load_words("", args.arabic, auto=True)
        elif args.words_text is not None:
            parts = [w for w in re.split(r"[,،\s]+", args.words_text) if w]
            words = validate_words(parts, args.arabic)
        else:
            auto = str(args.words).lower() == "auto" if args.words else args.source.lower() == "demo"
            path = args.words if (args.words and not auto) else (DEF_WORDS_AR if args.arabic else DEF_WORDS_EN)
            words = load_words(path, arabic=args.arabic, auto=auto)
    except (OSError, ValueError) as exc:
        p.error(str(exc))

    set_t6(args.t6)
    if args.compare_t6:
        from .t6_compare import format_table, run_comparison
        try:
            summary = run_comparison(args.output, source=args.source, words=words,
                                     arabic=args.arabic, bent=args.bent,
                                     max_frames=args.frames or 120)
        except (OSError, ValueError) as exc:
            p.error(str(exc))
        print(format_table(summary))
        print(json.dumps({"csv": str(Path(args.output) / "t6_comparison.csv"),
                          "json": str(Path(args.output) / "t6_comparison.json"),
                          "frames": summary["input"]["frames_used"],
                          "grid_found": summary["end_to_end"]["grid_found_both"],
                          "words_agree": summary["end_to_end"]["words_agree"]},
                         ensure_ascii=False, indent=2))
        return
    if not args.no_window:
        if sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
            p.error("No desktop display detected. Add --no-window to save results without opening a window.")
        ui = getattr(cv2, "currentUIFramework", None)
        if ui is not None and not ui():
            p.error("OpenCV has no desktop GUI backend. Use --no-window or install only opencv-python in a fresh environment.")

    app = None
    try:
        app = App(args, words)
        if args.output_video:
            summary = app.write_video(args.output_video, args.frames)
            print(json.dumps(summary, ensure_ascii=False))
        elif args.no_window:
            app.run_without_window(args.frames or 60)
        else:
            app.run()
    except (OSError, ValueError, cv2.error) as exc:
        p.error(str(exc))
    finally:
        if app is not None:
            app.src.release()
        if not args.no_window and app is not None:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass






if __name__ == "__main__":
    main()
