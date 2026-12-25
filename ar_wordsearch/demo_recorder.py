"""

    python -m ar_wordsearch.demo_recorder --source 0 --words words.txt --out demo.mp4
    python -m ar_wordsearch.demo_recorder --source clip.mp4 --words words.txt --out demo.mp4
"""
from __future__ import annotations

import argparse
import sys
import time
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np

from .solver import App, load_words, write_image

CAPTION_H = 64


def caption(frame: np.ndarray, text: str, sub: str, source_kind: str) -> np.ndarray:
    """Burn the stage caption and the source kind onto the frame."""
    out = frame.copy()
    h, w = out.shape[:2]
    band = np.zeros((CAPTION_H, w, 3), np.uint8)
    band[:] = (24, 20, 18)
    out[0:CAPTION_H] = cv2.addWeighted(out[0:CAPTION_H], 0.15, band, 0.85, 0.0)
    cv2.putText(out, text, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, sub, (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (170, 220, 255), 1, cv2.LINE_AA)
    tag = "SOURCE: LIVE CAMERA" if source_kind == "camera" else "SOURCE: VIDEO FILE (not a live camera)"
    (tw, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    colour = (90, 240, 120) if source_kind == "camera" else (60, 180, 255)
    cv2.putText(out, tag, (w - tw - 14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, colour, 1, cv2.LINE_AA)
    return out


def run_stage(source: str, words, arabic: bool, bent: bool, frames: int, out_dir: Path,
              stage_no: int, title: str, sub: str, mirror: bool = False):
    """One stage: a fresh app, `frames` frames from the source, captioned."""
    args = Namespace(source=source, arabic=arabic, bent=bent, mirror=mirror, loop=True, enhance=1,
                     hold=1.0, pipeline=False, debug=False, motion_blur=False, max_side=640, cell=56,
                     blur_thr=0.0, no_tolerant=False, output=str(out_dir / ("stage%d" % stage_no)))
    app = App(args, words)
    kind = app.src.mode
    if kind == "camera" and source != "0":
        kind = "camera"
    out = []
    for _ in range(frames):
        ok, frame = app.src.read()
        if not ok or frame is None:
            break
        view = app.process_frame(frame)
        out.append(caption(view, title, sub, "camera" if app.src.mode == "camera" else "file"))
    still = out[-1] if out else None
    if still is not None:
        slug = "".join(ch for ch in title.lower().replace(".", " ") if ch.isalnum() or ch == " ").split()
        write_image(out_dir / ("stage%d_%s.png" % (stage_no, "_".join(slug[:2]))), still)
    summary = {"stage": stage_no, "title": title, "frames": len(out),
               "grid": (app.grid.rows, app.grid.cols) if app.grid is not None else None,
               "words": sorted({h.word for h in app.hits}), "state": app.state,
               "source_mode": app.src.mode}
    app.src.release()
    return out, summary


def record(source: str, words_path: str, out_path: str, frames_per_stage: int = 90,
           arabic_words_path: str | None = None, arabic_source: str | None = None) -> dict:
    words = load_words(words_path, arabic=False)
    ar_words = load_words(arabic_words_path, arabic=True) if arabic_words_path else words
    out_dir = Path(out_path).with_suffix("")
    out_dir.mkdir(parents=True, exist_ok=True)

    stages = [
        ("1. Launch", "one command, source open, state machine running", dict(arabic=False, bent=False)),
        ("2. Grid lock", "SEARCH to LOCK to READ on the printed sheet", dict(arabic=False, bent=False)),
        ("3. Word found", "found words drawn on the paper by inverse homography", dict(arabic=False, bent=False)),
        ("4. Arabic mode", "B1: Arabic sheet, letters and dots", dict(arabic=True, bent=False)),
        ("5. B2 free path", "Wasla: a word that turns, n cycles its paths", dict(arabic=False, bent=True)),
        ("6. Hand occlusion", "highlights stop at the hand, never cross it", dict(arabic=False, bent=False)),
    ]
    frames: list = []
    summaries = []
    for i, (title, sub, kw) in enumerate(stages, start=1):
        w = ar_words if kw["arabic"] else words
        # The Arabic stage needs an Arabic sheet; a stage without one reads nothing, so the
        # caller can point that stage at its own source instead of faking a result.
        src = (arabic_source if (kw["arabic"] and arabic_source) else source)
        stage_frames, summary = run_stage(src, w, kw["arabic"], kw["bent"], frames_per_stage,
                                          out_dir, i, title, sub)
        frames.extend(stage_frames)
        summaries.append(summary)

    if not frames:
        raise SystemExit("no frames were read from %r" % source)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
    for f in frames:
        writer.write(cv2.resize(f, (w, h)) if f.shape[:2] != (h, w) else f)
    writer.release()
    return {"output": out_path, "frames": len(frames), "seconds": round(len(frames) / 25.0, 1),
            "stages": summaries}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Record a captioned demo of the app")
    ap.add_argument("--source", default="0", help="camera index, video file or image folder")
    ap.add_argument("--words", default="words.txt")
    ap.add_argument("--arabic-words", default=None, help="word list for the Arabic stage")
    ap.add_argument("--arabic-source", default=None, help="separate source for the Arabic stage (an Arabic sheet)")
    ap.add_argument("--out", default="demo.mp4")
    ap.add_argument("--frames-per-stage", type=int, default=90, help="90 frames is 3.6 s at 25 fps")
    args = ap.parse_args(argv)
    started = time.time()
    result = record(args.source, args.words, args.out, args.frames_per_stage, args.arabic_words,
                    args.arabic_source)
    result["wall_seconds"] = round(time.time() - started, 1)
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
