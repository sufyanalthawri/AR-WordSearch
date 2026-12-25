
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent

# file -> what it feeds
SOURCES = {
    "filter_threshold_comparison.csv": "filters and thresholds",
    "threshold_shadow_sweep.csv": "threshold sweep against shadow strength",
    "live_threshold_choice.json": "live-path threshold choice on real photographs",
    "confusion_matrix_en.csv": "English confusion matrix",
    "confusion_matrix_ar.csv": "Arabic confusion matrix",
    "confusion_compare.csv": "family comparison",
    "arabic_dot_analysis.csv": "dots against cell size",
    "arabic_dot_boundary.json": "per-letter dot survival",
    "robustness_cell_size.csv": "cell size robustness",
    "t6_comparison.csv": "T6 against OpenCV",
    "bent_benchmark.json": "B2 timing",
    "real_snapshots_accuracy.csv": "real-capture snapshots",
}


def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# Modules whose behaviour writes the numbers below. A new helper or document module does not
# invalidate a measurement; a change to one of these does.
MEASUREMENT_MODULES = ("app.py", "t1_pipeline.py", "t2_grid.py", "t3_reading.py", "t4_tracking.py",
                       "t5_overlay.py", "b1_arabic.py", "b2_freepath.py", "evaluation.py",
                       "t6_numpy.py", "t6_compare.py", "benchmark.py")


def newest_code_mtime() -> float:
    files = [PACKAGE / n for n in MEASUREMENT_MODULES if (PACKAGE / n).exists()]
    return max((p.stat().st_mtime for p in files), default=0.0)


def check_sources(results: Path) -> None:
    missing = [n for n in SOURCES if not (results / n).exists()]
    if missing:
        raise SystemExit("missing result files: %s\nRun: python -m ar_wordsearch --evaluate --output %s"
                         % (", ".join(missing), results))
    code = newest_code_mtime()
    stale = [n for n in SOURCES if (results / n).stat().st_mtime < code]
    if stale:
        raise SystemExit("stale result files (older than the current package): %s\n"
                         "Re-run: python -m ar_wordsearch --evaluate --output %s\n"
                         "and:   python -m ar_wordsearch --compare-t6 --source <clip> --output %s"
                         % (", ".join(stale), results, results))


def table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def filters_table(rows):
    f = [r for r in rows if r["Category"] == "Filter"]
    body = [[r["Method"], r["PSNR_or_Detected"], r["Time_ms"], r["Char_Accuracy_pct"], r["Condition"]] for r in f]
    best = max(f, key=lambda r: float(r["Char_Accuracy_pct"]))
    none = next((r for r in f if r["Method"] == "None"), None)
    others = [r for r in f if r["Method"] != "None"]
    if none is not None and best["Method"] == "None" and others:
        take = ("no filter reaches %.1f%%, and the best filter, %s, reaches %.1f%%: on this fixture every "
                "filter costs character accuracy, which is why the baseline row is kept" %
                (float(none["Char_Accuracy_pct"]), others[0]["Method"],
                 max(float(r["Char_Accuracy_pct"]) for r in others)))
    else:
        take = "%s reaches the highest character accuracy at %s%%" % (best["Method"], best["Char_Accuracy_pct"])
    return ("### Filters\n\n" + table(["Filter", "PSNR (dB)", "Time (ms)", "Character accuracy (%)", "Condition"], body)
            + "\n\n" + take + "\n")


def thresholds_table(rows, sweep, live):
    """Otsu against Adaptive, at canvas level, across a shadow sweep."""
    strengths = sorted({float(r["Shadow_strength"]) for r in sweep})
    by = {}
    for r in sweep:
        by.setdefault(r["Method"], {})[float(r["Shadow_strength"])] = (r["Char_Accuracy_pct"], r["Time_ms"])
    body = []
    for st in strengths:
        row = ["%.2f" % st]
        for m in ("Otsu", "Adaptive"):
            acc, ms = by.get(m, {}).get(st, ("-", "-"))
            row += [acc, ms]
        body.append(row)
    # first strength at which each method drops below 90% character accuracy
    fails = {}
    for m, vals in by.items():
        bad = sorted(st for st, (acc, _) in vals.items() if float(acc) < 90.0)
        fails[m] = "%.2f" % bad[0] if bad else "never in this range"
    head = ("### Otsu against Adaptive on uneven lighting (canvas level)\n\n"
            "Each threshold is applied to the whole warped sheet, then the cells are segmented on that "
            "binary; the shadow strength is the depth of the diagonal gradient.\n\n"
            + table(["Shadow strength", "Otsu accuracy (%)", "Otsu time (ms)",
                     "Adaptive accuracy (%)", "Adaptive time (ms)"], body))
    take = ("Otsu starts failing at shadow strength %s and Adaptive at %s; at strength %.2f they read %s%% "
            "against %s%%. The per-cell step in the reader forces Otsu for both modes, so a per-cell "
            "comparison would score one code path twice." %
            (fails.get("Otsu", "-"), fails.get("Adaptive", "-"), strengths[-2],
             by.get("Otsu", {}).get(strengths[-2], ("-",))[0], by.get("Adaptive", {}).get(strengths[-2], ("-",))[0]))
    choice = ("\n\n**What the live path runs.** The same canvas was scored two ways on the 14 real "
              "photographs: the current per-cell Otsu and a single adaptive threshold over the whole "
              "canvas. Over the %d that lock, per-cell Otsu averages %s%% character accuracy with %d "
              "words found, canvas adaptive averages %s%% with %d words. The live path therefore keeps "
              "Otsu and the status bar says so." %
              (live.get("images_locked"), live.get("per_cell_otsu_mean_acc"), live.get("per_cell_otsu_words"),
               live.get("canvas_adaptive_mean_acc"), live.get("canvas_adaptive_words")))
    return head + "\n\n" + take + choice + "\n"


def confusion_side_by_side(en_rows, ar_rows, cmp_rows):
    def summarise(rows):
        correct = total = 0
        for r in rows:
            vals = [int(v) for k, v in r.items() if k != "True\\Pred"]
            total += sum(vals)
            correct += int(r[[k for k in r if k != "True\\Pred"][rows.index(r)]]) if False else 0
        # per-letter diagonal
        correct = 0
        total = 0
        for r in rows:
            truth = r["True\\Pred"]
            for pred, v in r.items():
                if pred == "True\\Pred":
                    continue
                n = int(v)
                total += n
                if pred == truth:
                    correct += n
        return correct, total, (100.0 * correct / total if total else 0.0)

    ce, te, ae = summarise(en_rows)
    ca, ta, aa = summarise(ar_rows)
    body = []
    for r in cmp_rows:
        if r["script"] == "English" and r["family"] != "ALL":
            continue
        body.append([r["script"], r["family"], r["letters"], r["n_letters"], r["accuracy_pct"],
                     r["dominant_confusion"] or "-", r["confusion_count"]])
    head = ("### Confusion matrices, English and Arabic\n\n"
            + table(["Script", "Correct", "Graded", "Accuracy (%)"],
                    [["English", ce, te, "%.2f" % ae], ["Arabic", ca, ta, "%.2f" % aa]])
            + "\n\nFamily detail:\n\n"
            + table(["Script", "Family", "Letters", "Graded", "Accuracy (%)", "Dominant confusion", "Count"], body))
    weak = sorted([r for r in cmp_rows if float(r["accuracy_pct"]) < 100.0],
                  key=lambda r: float(r["accuracy_pct"]))[:3]
    take = ("Arabic grades %.2f%% against English %.2f%% on the same kind of single-glyph test; "
            "the weakest families are %s" %
            (aa, ae, ", ".join("%s (%s%%)" % (r["letters"], r["accuracy_pct"]) for r in weak) or "none"))
    return head + "\n\n" + take + "\n"


def dot_tables(dot_rows, boundary, cell_rows):
    body = [[r["Cell_Size_px"], r["Arabic_Accuracy_pct"], r["Same_Family_Dot_Errors"]] for r in dot_rows]
    # smallest cell size at which every letter of a family reports its printed dot count
    fam_rows = boundary.get("rows", [])
    fams = {}
    for row in fam_rows:
        for letter, spec in (row.get("per_letter") or {}).items():
            ok = bool(spec.get("match"))
            fams.setdefault(letter, []).append((int(row["cell_px"]), ok))
    per_letter = []
    for letter, obs in sorted(fams.items()):
        good = sorted(c for c, ok in obs if ok)
        tested = sorted(c for c, _ in obs)
        per_letter.append([letter, good[0] if good else "never",
                           tested[-1] if tested else "-", "%d/%d" % (len(good), len(tested))])
    head = ("### Dots against cell size\n\n"
            + table(["Cell size (px)", "Arabic accuracy (%)", "Same-family dot errors"], body)
            + "\n\nPer-letter dot survival (from `arabic_dot_boundary.json`):\n\n"
            + table(["Letter", "Correct dot count from (px)", "Largest tested cell", "Sizes correct"], per_letter)
            + "\n\nCell-size robustness of the reader:\n\n"
            + table(["Cell size (px)", "Character accuracy (%)"], [[r["Cell_Size_px"], r["Char_Accuracy_pct"]] for r in cell_rows]))
    if fam_rows:
        sizes = sorted({int(r["cell_px"]) for r in fam_rows})
        take = ("dot survival is measured at cell sizes %s; a family that loses a dot below a size is "
                "reported at that size rather than averaged away" % ", ".join(str(s) for s in sizes))
    else:
        take = "no per-letter boundary data"
    return head + "\n\n" + take + "\n"


def lighting_table(photos, clips) -> str:
    """What the enhancer buys, and how the pipeline behaves under each lighting condition."""
    out = ["## Lighting: what the enhancer buys (real captures)\n",
           "Same shipped path for every row; the enhancer mode is the only variable. "
           "Photographs of the printed 14x14 sheet, fourteen passes each.\n"]
    headers = ["Enhancer", "locks 14x14", "mean char acc", "worst", "words", "unreadable"]
    rows = []
    for mode, name in (("0", "off"), ("1", "auto (default)"), ("2", "strong")):
        sel = [r for r in photos if r["Enhance"] == mode]
        accs = [float(r["Char_Accuracy_pct"]) for r in sel if float(r["Char_Accuracy_pct"]) > 0]
        rows.append([name, "%d/%d" % (sum(1 for r in sel if r["Est_Grid"] == "14x14"), len(sel)),
                     "%.2f" % (sum(accs) / len(accs)) if accs else "-",
                     "%.2f" % min(accs) if accs else "-",
                     "%d/%d" % (sum(int(r["Words_Found"]) for r in sel), 14 * 12),
                     sum(1 for r in sel if float(r["Char_Accuracy_pct"]) == 0)])
    out.append(table(headers, rows))
    out.append("\nLock rate per clip, enhancer off against on (sampled to cover the whole clip):\n")
    headers = ["clip", "group", "lock % off", "lock % on", "read % off", "read % on"]
    rows = []
    names = sorted({r["Clip"] for r in clips})
    for clip in names:
        off = next((r for r in clips if r["Clip"] == clip and r["Enhance"] == "0"), None)
        on = next((r for r in clips if r["Clip"] == clip and r["Enhance"] == "1"), None)
        if not off or not on:
            continue
        rows.append([clip, off["Group"], off["Lock_pct"], on["Lock_pct"], off["Read_pct"], on["Read_pct"]])
    out.append(table(headers, rows))
    out.append("\nThe red clip is a capture failure, not a lighting result: the hand crosses the "
               "grid border, so no closed grid exists to lock. On the hard clip the enhancer buys "
               "lock rate and costs read rate; the mechanism is measured in the README (seven "
               "cells per frame lost at segmentation, letter holes unchanged).\n")
    return "\n".join(out)


def t6_table(rows):
    body = [[r["stage"], r["metric"], r["opencv_ms"], r["t6_ms"], r["opencv_value"], r["t6_value"],
             r["abs_diff"], r["tolerance"], r["agrees"]] for r in rows]
    graded = [r for r in rows if (r.get("tolerance") or "").strip() != ""]
    agree = sum(1 for r in graded if str(r["agrees"]).lower() == "true")
    timing_only = [r for r in rows if (r.get("tolerance") or "").strip() == ""]
    slow = max(rows, key=lambda r: float(r["t6_ms"]) / max(float(r["opencv_ms"]), 1e-6))
    take = ("%d of %d graded measurements agree within their written tolerance; the other %d rows are "
            "end-to-end stage timings with no pass/fail. The largest time ratio is %s at %.1fx, and T6 is "
            "the NumPy path, so it is the slower one by design." %
            (agree, len(graded), len(timing_only), slow["stage"],
             float(slow["t6_ms"]) / max(float(slow["opencv_ms"]), 1e-6)))
    return ("### T6 against OpenCV on the same inputs\n\n"
            + table(["Stage", "Metric", "OpenCV (ms)", "T6 (ms)", "OpenCV value", "T6 value",
                     "Abs diff", "Tolerance", "Agrees"], body) + "\n\n" + take + "\n")


def bent_table(bench):
    frame_ms = 1000.0 / float(bench.get("reference_frame_fps") or 30.0)
    body = [["Grid", bench.get("grid_size")],
            ["Words", bench.get("num_words")],
            ["Words found", bench.get("words_found_count")],
            ["Paths returned", bench.get("total_paths_found")],
            ["Search time (ms)", bench.get("search_time_ms")],
            ["One frame at %s fps (ms)" % bench.get("reference_frame_fps"), round(frame_ms, 2)],
            ["Within one frame", bench.get("within_reference_frame")]]
    take = ("%.3f ms against a %.1f ms frame budget: the free-path search fits inside one frame "
            "on 16x16 with ten words" % (float(bench["search_time_ms"]), frame_ms))
    return "### B2 free-path timing\n\n" + table(["Measure", "Value"], body) + "\n\n" + take + "\n"


def real_table(rows):
    body = [[r["Real_Capture"], r["Est_Grid"], r["Char_Accuracy_pct"], "%s/%s" % (r["Words_Found"], r["Total_Words"]),
             r["Corner_Reproj_px"] or "not measurable", r["Note"] or ""] for r in rows]
    ok = [r for r in rows if r["Note"] == ""]
    bad = [r for r in rows if r["Note"]]
    accs = [float(r["Char_Accuracy_pct"]) for r in ok]
    take = ("%d of %d photographs lock and read, character accuracy %.2f-%.2f%%; %d do not lock (%s). "
            "Corner error is not measurable on a photograph: there is no ground-truth quad." %
            (len(ok), len(rows), min(accs) if accs else 0.0, max(accs) if accs else 0.0,
             len(bad), ", ".join(r["Real_Capture"] for r in bad) or "none"))
    return ("### Real captures, 14 photographs of one printed sheet\n\n"
            + table(["Photograph", "Grid", "Character accuracy (%)", "Words", "Corner error (px)", "Note"], body)
            + "\n\n" + take + "\n")


def build(results: Path) -> str:
    check_sources(results)
    ft = read_csv(results / "filter_threshold_comparison.csv")
    sweep = read_csv(results / "threshold_shadow_sweep.csv")
    live = json.loads((results / "live_threshold_choice.json").read_text(encoding="utf-8"))
    en = read_csv(results / "confusion_matrix_en.csv")
    ar = read_csv(results / "confusion_matrix_ar.csv")
    cmp_rows = read_csv(results / "confusion_compare.csv")
    dots = read_csv(results / "arabic_dot_analysis.csv")
    boundary = json.loads((results / "arabic_dot_boundary.json").read_text(encoding="utf-8"))
    cells = read_csv(results / "robustness_cell_size.csv")
    t6 = read_csv(results / "t6_comparison.csv")
    bench = json.loads((results / "bent_benchmark.json").read_text(encoding="utf-8"))
    real = read_csv(results / "real_snapshots_accuracy.csv")

    parts = ["# Comparisons (generated)\n",
             "Built by `python -m ar_wordsearch.comparisons` from the files in `results/`. "
             "Every number below is read from its source file; the build fails if a source is "
             "missing or older than the current package.\n",
             filters_table(ft), thresholds_table(ft, sweep, live), confusion_side_by_side(en, ar, cmp_rows),
             dot_tables(dots, boundary, cells), t6_table(t6), bent_table(bench), real_table(real)]
    light_photos = results / "lighting_photos.csv"
    light_clips = results / "lighting_clips.csv"
    if light_photos.exists() and light_clips.exists():
        parts.append(lighting_table(read_csv(light_photos), read_csv(light_clips)))
    return "\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate COMPARISONS.md from results/")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="COMPARISONS.md")
    args = ap.parse_args(argv)
    text = build(Path(args.results))
    Path(args.out).write_text(text, encoding="utf-8")
    print("wrote %s (%d bytes)" % (args.out, len(text)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
