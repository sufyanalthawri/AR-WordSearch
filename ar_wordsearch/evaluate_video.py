
from __future__ import annotations

import csv
import json
import os
import platform
import re
import time
from argparse import Namespace
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .app import App
from .config import E_NAMES, ENH_NAMES, F_NAMES, INP_NAMES, M_NAMES, T_NAMES, TR_NAMES
from .utils import backend_name, write_image

SCHEMA = "ar-wordsearch/video-eval/1"

# Column order of the cumulative index. One row per evaluated video, so two clips can be
# compared side by side in a spreadsheet without opening the per-run files.
INDEX_FIELDS = [
    "run_id", "started_at", "source_name", "source", "language", "words_total",
    "words_found", "words_doubtful", "words_announced", "found_pct", "off_list_hits",
    "grid", "lock_pct", "read_pct", "accepted_reads", "frames_processed", "stride", "frame_limit",
    "median_frame_ms", "fps", "read_ms", "best_frame", "best_frame_s",
    "t6", "settings_summary", "error", "run_file",
]

STAGES = ("prep", "track", "read", "search", "render")


# --------------------------------------------------------------------------- helpers

def _slug(text: str) -> str:
    """A filename-safe stem that keeps Arabic and Latin letters and the usual separators."""
    stem = re.sub(r"[^0-9A-Za-z\u0600-\u06FF._-]+", "-", str(text)).strip("-._")
    return stem or "source"


def _unique_run_dir(runs: Path, run_id: str) -> Tuple[str, Path]:
    """Never overwrite an earlier run: a repeat on the same second gets a -2, -3 suffix."""
    candidate, n = run_id, 1
    while (runs / f"{candidate}.json").exists() or (runs / candidate).exists():
        n += 1
        candidate = f"{run_id}-{n}"
    path = runs / candidate
    path.mkdir(parents=True, exist_ok=False)
    return candidate, path


def _settings(args, app: App) -> Dict[str, object]:
    """The exact settings this run used, named the way the UI and the flags name them."""
    cfg = app.current_cfg()
    return {
        "arabic_two_step": bool(args.arabic),
        "bent_free_path": bool(args.bent),
        "tolerant_search": not bool(args.no_tolerant),
        "enhancement": ENH_NAMES[args.enhance],
        "quality": getattr(args, "quality", None),
        "max_side": args.max_side,
        "cell": args.cell,
        "t6": bool(getattr(args, "t6", False)),
        "motion_blur": bool(args.motion_blur),
        "mirror": bool(args.mirror),
        "blur_thr": args.blur_thr,
        "hold_s": args.hold,
        "threads": getattr(args, "threads", None),
        "filter": F_NAMES[cfg[0]],
        "threshold": T_NAMES[cfg[1]],
        "edge": E_NAMES[cfg[2]],
        "morphology": M_NAMES[cfg[3]],
        "morph_k": cfg[4],
        "tracker": TR_NAMES[app.tracker_mode],
        "inpaint": INP_NAMES[app.inpaint_mode],
    }


def _environment() -> Dict[str, str]:
    return {
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "backend": backend_name(),
        "platform": platform.platform(),
    }


def _command(source: str, words: List[str], arabic: bool, out: str, extra: List[str]) -> str:
    """The command that reproduces this run, in the form the operator would type."""
    parts = ['python -m ar_wordsearch --source "%s"' % source]
    if arabic:
        parts.append("--arabic")
    parts.append('--words-text "%s"' % " ".join(words))
    parts.extend(extra)
    parts.append("--evaluate")
    parts.append('--output "%s"' % out)
    return " ".join(parts)


# --------------------------------------------------------------------------- evaluator

class VideoEvaluator:
    """Run the shipped App over one real capture and write the run's record."""

    def __init__(self, source: str, words: List[str], args, out_dir: str,
                 stride: int = 1, frame_limit: Optional[int] = None):
        self.source = str(source)
        self.words = list(words)
        self.args = args
        self.out_dir = Path(out_dir)
        self.stride = max(1, int(stride))
        self.frame_limit = frame_limit
        self.language = "arabic" if args.arabic else "latin"
        self.runs_dir = self.out_dir / "runs"

    # -- one run ----------------------------------------------------------------

    def run(self) -> Dict[str, object]:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        started = datetime.now()
        run_id, run_dir = _unique_run_dir(
            self.runs_dir, "%s__%s__%s" % (_slug(Path(self.source).stem or "source"),
                                           self.language, started.strftime("%Y%m%d-%H%M%S")))

        ns = Namespace(
            source=self.source, arabic=bool(self.args.arabic), bent=bool(self.args.bent),
            mirror=bool(self.args.mirror), loop=False, enhance=int(self.args.enhance),
            hold=float(self.args.hold), pipeline=False, debug=False,
            motion_blur=bool(self.args.motion_blur), max_side=int(self.args.max_side),
            cell=int(self.args.cell), blur_thr=float(self.args.blur_thr),
            no_tolerant=bool(self.args.no_tolerant), output=str(run_dir),
            frames=self.frame_limit, realtime=False, settings=False, tune_time=140.0,
            autotune=False,
        )

        record: Dict[str, object] = {
            "schema": SCHEMA,
            "run_id": run_id,
            "started_at": started.isoformat(timespec="seconds"),
            "source": {"path": os.path.abspath(self.source), "name": Path(self.source).name},
            "language": self.language,
            "arabic": bool(self.args.arabic),
            "words": {"list": self.words, "total": len(self.words)},
            "environment": _environment(),
            "error": None,
            "notes": [],
        }

        t_start = time.perf_counter()
        app = App(ns, self.words)
        try:
            result = self._loop(app, record)
        except Exception as exc:  # a crash must not lose the record of the frames already run
            record["error"] = "%s: %s" % (type(exc).__name__, exc)
            record["result"] = None
            record["settings"] = _settings(self.args, app)
            self._finish(record, run_id, run_dir, t_start, app)
            raise
        finally:
            try:
                app.src.release()
            except Exception:
                pass

        record["result"] = result
        record["settings"] = _settings(self.args, app)
        self._finish(record, run_id, run_dir, t_start, app)
        return record

    # -- frame loop -------------------------------------------------------------

    def _loop(self, app: App, record: Dict[str, object]) -> Dict[str, object]:
        src = app.src
        total = None
        if src.mode == "video" and src.cap is not None:
            total = int(src.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) or None
        elif src.mode == "folder":
            total = len(src.files)
        elif src.mode == "image":
            total = 1

        record["source"].update({
            "mode": src.mode,
            "fps": round(float(src.src_fps), 3) if src.src_fps else None,
            "frames_total": total,
            "width": None, "height": None,
        })

        frame_ms: List[float] = []
        states: Counter = Counter()
        processed = locked = read_frames = 0
        reads_seen = 0
        idx = 0
        peak_count, peak_idx, peak_view, peak_raw, peak_words = -1, None, None, None, []

        while True:
            ok, frame = src.read()
            if not ok or frame is None or getattr(frame, "size", 0) == 0:
                break
            idx += 1
            if self.stride > 1 and (idx - 1) % self.stride:
                continue
            if self.frame_limit is not None and processed >= self.frame_limit:
                break

            t0 = time.perf_counter()
            view = app.process_frame(frame)
            frame_ms.append((time.perf_counter() - t0) * 1000.0)
            processed += 1
            single_image = src.mode == "image"  # a still hands the same frame back forever

            if processed == 1:
                record["source"]["width"] = int(frame.shape[1])
                record["source"]["height"] = int(frame.shape[0])

            states[app.state] += 1
            if app.grid is not None:
                locked += 1
            reads = app.voter.reads if app.voter is not None else 0
            if reads > reads_seen:
                read_frames += 1
                reads_seen = reads

            # The frame worth showing: the one with the most confirmed words so far.
            exact = sorted({h.word for h in app.visible_hits() if not h.doubtful})
            if len(exact) > peak_count:
                peak_count = len(exact)
                peak_idx = idx
                peak_words = exact
                peak_view = view.copy()
                peak_raw = frame.copy()

            if single_image:
                break

        # ---- everything below is read back from the App, never assumed ----
        mat = app.voter.mat if app.voter is not None else None
        found_exact = sorted(w for w, r in app.best_seen.items() if not r["doubtful"])
        found_doubt = sorted(w for w, r in app.best_seen.items()
                             if r["doubtful"] and w not in found_exact)
        missing = [w for w in self.words if w not in found_exact and w not in found_doubt]
        outside = sorted(set(app.best_seen) - set(self.words))

        fps = float(src.src_fps) if src.src_fps else None
        peak_s = round(peak_idx / fps, 2) if (peak_idx and fps) else None

        if peak_view is not None:
            write_image(Path(app.output) / "best_frame.jpg", peak_view)
            write_image(Path(app.output) / "best_frame_raw.jpg", peak_raw)
            write_image(Path(app.output) / "last_frame.jpg", app.last_view)
            app.save_results(strict=False)

        timings = {name: round(app.timer.stage_ms(name), 2) for name in STAGES
                   if name in app.timer.stages}
        median_frame = round(float(np.median(frame_ms)), 2) if frame_ms else None

        result: Dict[str, object] = {
            "frames": {
                "source_total": total,
                "processed": processed,
                "stride": self.stride,
                "frame_limit": self.frame_limit,
                "early_stop": bool(self.frame_limit and processed >= self.frame_limit),
            },
            "grid": {
                "rows": app.grid.rows if app.grid is not None else None,
                "cols": app.grid.cols if app.grid is not None else None,
                "locked_frames": locked,
                "lock_pct": round(100.0 * locked / processed, 2) if processed else None,
                "full_detect_pct": round(100.0 * app.full_frames / max(app.frames, 1), 2),
            },
            "reading": {
                "accepted_reads": int(app.voter.reads) if app.voter is not None else 0,
                "frames_with_read": read_frames,
                "read_pct": round(100.0 * read_frames / processed, 2) if processed else None,
                "matrix_rows": len(mat) if mat else None,
                "matrix_cols": len(mat[0]) if mat else None,
            },
            "words": {
                "total": len(self.words),
                "found": found_exact,
                "found_count": len(found_exact),
                "found_pct": round(100.0 * len(found_exact) / len(self.words), 1) if self.words else None,
                "found_doubtful": found_doubt,
                "missing": missing,
                "announced_outside_list": outside,
            },
            "best_frame": {
                "index": peak_idx,
                "second": peak_s,
                "confirmed_words": peak_words,
                "confirmed_count": peak_count if peak_count >= 0 else None,
            },
            "timings_ms": dict(timings, frame_median=median_frame,
                               fps_median=round(1000.0 / median_frame, 2) if median_frame else None),
            "states": dict(states),
        }

        # A number that could not be measured stays null, with the reason beside it.
        notes: List[str] = record["notes"]
        if processed == 0:
            record["error"] = "no frame could be read from %s" % self.source
            result["words"].update({"found": None, "found_count": None, "found_pct": None})
            result["best_frame"].update({"index": None, "second": None, "confirmed_count": None})
        elif locked == 0:
            record["error"] = ("the grid was never detected in %d processed frames, so no word "
                               "could be measured" % processed)
            result["words"].update({"found": None, "found_count": None, "found_pct": None})
        elif read_frames == 0:
            notes.append("the grid locked but no read was accepted; the word counts are zero "
                         "because nothing was read, not because the sheet was empty")
        if self.stride > 1:
            notes.append("stride %d: only every %dth frame was processed" % (self.stride, self.stride))
        if result["frames"]["early_stop"]:
            notes.append("stopped at the --frames limit of %d" % self.frame_limit)
        if outside:
            notes.append("the search vocabulary is the supplied word list, so a word outside it "
                         "can only come from a bookkeeping error; these did")
        return result

    # -- record + index ---------------------------------------------------------

    def _finish(self, record: Dict[str, object], run_id: str, run_dir: Path,
                t_start: float, app: App) -> None:
        record["finished_at"] = datetime.now().isoformat(timespec="seconds")
        record["duration_s"] = round(time.perf_counter() - t_start, 2)
        extra = []
        if self.args.bent:
            extra.append("--bent")
        if self.args.no_tolerant:
            extra.append("--no-tolerant")
        extra.append("--enhance %d" % int(self.args.enhance))
        if getattr(self.args, "quality", None):
            extra.append("--quality %s" % self.args.quality)
        if getattr(self.args, "t6", False):
            extra.append("--t6")
        if self.stride > 1:
            extra.append("--eval-stride %d" % self.stride)
        if self.frame_limit:
            extra.append("--frames %d" % self.frame_limit)
        record["reproduce"] = _command(self.source, self.words, bool(self.args.arabic),
                                       str(self.out_dir), extra)
        record["artifacts"] = {
            "run_file": str(run_dir / "run.json"),
            "best_frame": str(run_dir / "best_frame.jpg") if (run_dir / "best_frame.jpg").exists() else None,
            "best_frame_raw": str(run_dir / "best_frame_raw.jpg") if (run_dir / "best_frame_raw.jpg").exists() else None,
            "last_frame": str(run_dir / "last_frame.jpg") if (run_dir / "last_frame.jpg").exists() else None,
            "app_hits": str(run_dir / "hits.json") if (run_dir / "hits.json").exists() else None,
        }

        (run_dir / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
        self._update_index(record)

    def _update_index(self, record: Dict[str, object]) -> None:
        """Append the run to the cumulative index. JSON is the source, the CSV is rebuilt from it."""
        res = record.get("result") or {}
        words = res.get("words") or {}
        grid = res.get("grid") or {}
        tim = res.get("timings_ms") or {}
        best = res.get("best_frame") or {}
        frames = res.get("frames") or {}
        settings = record.get("settings") or {}
        settings_summary = " | ".join("%s=%s" % (k, settings[k]) for k in
                                      ("enhancement", "quality", "max_side", "cell", "bent_free_path",
                                       "tolerant_search", "filter", "threshold", "morphology", "t6")
                                      if k in settings)

        row = {
            "run_id": record["run_id"],
            "started_at": record["started_at"],
            "source_name": record["source"]["name"],
            "source": record["source"]["path"],
            "language": record["language"],
            "words_total": len(record["words"]["list"]),
            # The App's own "FOUND n/m" counts a doubtful hit as found, so the record shows
            # both: words_found is confirmed only, words_announced is what the screen shows.
            "words_found": words.get("found_count"),
            "words_doubtful": len(words.get("found_doubtful") or []),
            "words_announced": (None if words.get("found_count") is None
                                else words["found_count"] + len(words.get("found_doubtful") or [])),
            "found_pct": words.get("found_pct"),
            "off_list_hits": len(words.get("announced_outside_list") or []),
            "grid": ("%sx%s" % (grid.get("rows"), grid.get("cols"))) if grid.get("rows") else None,
            "lock_pct": grid.get("lock_pct"),
            "read_pct": (res.get("reading") or {}).get("read_pct"),
            "accepted_reads": (res.get("reading") or {}).get("accepted_reads"),
            "frames_processed": frames.get("processed"),
            "stride": frames.get("stride"),
            "frame_limit": frames.get("frame_limit"),
            "median_frame_ms": tim.get("frame_median"),
            "fps": tim.get("fps_median"),
            "read_ms": tim.get("read"),
            "best_frame": best.get("index"),
            "best_frame_s": best.get("second"),
            "t6": bool(getattr(self.args, "t6", False)),
            "settings_summary": settings_summary,
            "error": record.get("error"),
            "run_file": record["artifacts"]["run_file"],
        }

        index_json = self.out_dir / "evaluation_index.json"
        rows: List[Dict[str, object]] = []
        if index_json.exists():
            try:
                loaded = json.loads(index_json.read_text(encoding="utf-8"))
                rows = [r for r in loaded if r.get("run_id") != row["run_id"]]
            except (OSError, ValueError):
                rows = []
        rows.append(row)
        rows.sort(key=lambda r: str(r.get("started_at") or ""))
        index_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

        with (self.out_dir / "evaluation_index.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=INDEX_FIELDS, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)


def evaluate_video(source: str, words: List[str], args, out_dir: str,
                   stride: int = 1, frame_limit: Optional[int] = None) -> Dict[str, object]:
    """Evaluate one real capture and save the run. Returns the record."""
    return VideoEvaluator(source, words, args, out_dir, stride=stride,
                          frame_limit=frame_limit).run()
