from argparse import Namespace
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .app import App
from .config import ENGLISH_26, FONT_FILES_EN
from .evaluation import generate_synthetic_puzzle, warp_paper_to_scene
from .t1_pipeline import add_gaussian_noise, add_motion_blur, add_synthetic_shadow
from .t2_grid import align_corners
from .t3_reading import read_canvas, search_exact
from .utils import load_words, read_image, write_image

WORDS = ['CAMERA', 'PIXEL', 'FILTER', 'EDGE', 'MATCH', 'VISION', 'ZZZZZZ']
FIRST = ['CAMERA', 'PIXEL', 'FILTER', 'EDGE', 'MATCH']
SECOND = ['CAMERA', 'VISION', 'EDGE']


def make_app(out, words=WORDS, arabic=False, bent=False):
    args = Namespace(source='demo', arabic=arabic, bent=bent, loop=False, mirror=False,
        enhance=1, hold=0, pipeline=False,
        debug=False, motion_blur=False, max_side=640, cell=56,
        blur_thr=12., no_tolerant=False, output=str(out))
    return App(args, words)


def run_sequence(out_dir):
    out = Path(out_dir)
    out.mkdir(exist_ok=True, parents=True)
    app = make_app(out / 'sequence_live_metrics')
    paper, truth, grid = generate_synthetic_puzzle(FIRST, n=12, seed=901, cell=64)
    warm, _, warm_grid = generate_synthetic_puzzle(FIRST, n=12, seed=901, cell=64, paper_bgr=(167, 215, 250))
    next_paper, next_truth, next_grid = generate_synthetic_puzzle(SECOND, n=12, seed=148, cell=64)
    rows = []
    timings = []
    for stage, count in [('stable', 50), ('rotation_tilt', 40), ('large_shift', 22),
                         ('warm_shadow', 24), ('hand_25pct', 20), ('thin_pen', 12),
                         ('motion_blur', 12), ('replace_same_pose', 44),
                         ('paper_removed', 7), ('reenter_new_pose', 25)]:
        for i in range(count):
            if stage == 'paper_removed':
                frame = np.full((720, 1280, 3), (75, 105, 145), np.uint8)
                target = None
                expected = set()
            else:
                mode_paper, mode_grid, true_grid = paper, grid, truth
                angle, shift, tilt, scale = 8, (0, 0), 9, .49
                if stage == 'rotation_tilt':
                    angle, shift, tilt = 8 + 38*i/(count-1), (i, -i/3), 9 + 21*i/(count-1)
                if stage in {'large_shift', 'warm_shadow', 'hand_25pct', 'thin_pen', 'motion_blur', 'replace_same_pose'}:
                    angle, shift, tilt = 46, (250, -56), 30
                if stage in {'warm_shadow', 'hand_25pct', 'thin_pen', 'motion_blur', 'replace_same_pose'}:
                    mode_paper, mode_grid = warm, warm_grid
                if stage in {'replace_same_pose', 'reenter_new_pose'}:
                    mode_paper, mode_grid, true_grid = next_paper, next_grid, next_truth
                if stage == 'reenter_new_pose':
                    angle, shift, tilt = -24, (-260, -50), 24
                frame, target = warp_paper_to_scene(mode_paper, mode_grid, angle_deg=angle, scale=scale,
                            tilt_deg=tilt, shift_xy=shift)
                if stage in {'warm_shadow', 'hand_25pct', 'thin_pen', 'motion_blur'}:
                    frame = add_synthetic_shadow(frame, strength=.35)
                real_mask = None
                if stage in {'hand_25pct', 'thin_pen'}:
                    unit = np.float32([[0,0], [1,0], [1,1], [0,1]])
                    uv = (np.float32([[[.75,0], [1.,0], [1.,1], [.75,1]]]) if stage == 'hand_25pct'
                          else np.float32([[[.08,.54],[.92,.50],[.92,.53],[.08,.57]]]))
                    H = cv2.getPerspectiveTransform(unit, target)
                    poly = np.int32(np.rint(cv2.perspectiveTransform(uv, H)[0]))
                    real_mask = np.zeros(frame.shape[:2], np.uint8)
                    cv2.fillConvexPoly(real_mask, poly, 1)
                    frame[real_mask > 0] = (135, 166, 221) if stage == 'hand_25pct' else (18, 24, 31)
                if stage == 'motion_blur':
                    frame = add_motion_blur(frame, 23, 10)
                expected = set(SECOND if true_grid is next_truth else FIRST)
            det0 = app.full_frames
            reads0 = app.voter.reads if app.voter else 0
            t0 = time.perf_counter()
            view = app.process_frame(frame)
            elapsed = (time.perf_counter()-t0)*1000
            timings.append(elapsed)
            error = None
            if target is not None and app.last_pose is not None and app.grid is not None:
                reordered = align_corners(target, app.last_pose)
                error = float(np.linalg.norm(reordered-app.last_pose, axis=1).mean())
            words = set(h.word for h in app.hits)
            doubtful = set(h.word for h in app.hits if h.doubtful)
            if target is None:
                words = set() if app.grid is None else words
                doubtful &= words
                real_mask = None
            covered_change = None
            if real_mask is not None:
                # Avoid status panel in overlap accounting. Measure pixels that the app changed.
                interior = (real_mask > 0)
                interior[-128:] = False
                delta = np.max(np.abs(view.astype(np.int16)-frame.astype(np.int16)), axis=2)
                covered_change = float((delta[interior] > 5).mean()) if interior.any() else None
            rows.append({'stage':stage,'frame':i+1,'state':app.state,'ms':round(elapsed,3),
                'full_detection':app.full_frames-det0,'corner_error_px':round(error,3) if error is not None else None,
                'found':len(words & expected),'expected':len(expected),'false_positive':len(words-expected),
                'doubtful':len(doubtful),'words_found':' '.join(sorted(words)),
                'occluded_pixels_changed_fraction':round(covered_change,5) if covered_change is not None else None,
                'vote_read':int(app.voter is not None and app.voter.reads > reads0)})
            if i in {0,count-1}:
                write_image(out/f'sequence_{stage}_{i+1:02d}.jpg', view)
    with (out/'sequence_frames.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    by_stage = {}
    for stage in dict.fromkeys(r['stage'] for r in rows):
        records = [r for r in rows if r['stage'] == stage]
        err = [r['corner_error_px'] for r in records if r['corner_error_px'] is not None]
        occ = [r['occluded_pixels_changed_fraction'] for r in records if r['occluded_pixels_changed_fraction'] is not None]
        settle = next((r['frame'] for r in records if r['expected'] > 0 and r['found']==r['expected'] and not r['false_positive']), None)
        by_stage[stage] = {'frames':len(records),'median_processing_fps':round(1000/float(np.median([r['ms'] for r in records])),2),
            'p95_ms':round(float(np.percentile([r['ms'] for r in records],95)),2),
            'full_detection_pct':round(100*sum(r['full_detection'] for r in records)/len(records),2),
            'pose_frames':len(err),'median_corner_error_px':round(float(np.median(err)),2) if err else None,
            'last_found':records[-1]['found'],'last_words':records[-1]['words_found'],'expected':records[-1]['expected'],
            'last_false_positives':records[-1]['false_positive'],'last_state':records[-1]['state'],
            'first_all_expected_no_false':settle,
            'median_occluded_pixels_changed_fraction':round(float(np.median(occ)),5) if occ else None,
            'accepted_reads':sum(r['vote_read'] for r in records)}
    result = {'data_origin':'synthetic frame sequence, no physical capture or GUI/camera I/O timing',
              'size':[1280,720], 'frame_count':len(rows),'stages':by_stage,
              'median_processing_fps':round(1000/float(np.median(timings)),2),
              'initial_fixture_exact_found':sorted({h.word for h in search_exact(truth, WORDS)}),
              'replacement_fixture_exact_found':sorted({h.word for h in search_exact(next_truth, WORDS)})}
    (out/'sequence_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    app.src.release()
    return result


def grade_manifest(manifest, out_dir):
    """Score independently annotated real images without assuming camera timing."""
    manifest = Path(manifest).resolve()
    spec = json.loads(manifest.read_text(encoding='utf-8'))
    arabic = bool(spec.get('arabic', False))
    bent = bool(spec.get('bent', False))
    words = load_words(str(manifest.parent / spec['words']), arabic=arabic)
    if not spec['captures']:
        raise ValueError('Manifest has no annotated captures.')
    out = Path(out_dir)
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for i, item in enumerate(spec['captures'], start=1):
        app = make_app(out/'manifest_work', words, arabic, bent)
        path = manifest.parent / item['image']
        frame = read_image(str(path))
        if frame is None:
            raise ValueError(f'Invalid capture: {path}')
        # Repeat a single still only to exercise the same detector/reader. No live FPS is inferred.
        for _ in range(14):
            view = app.process_frame(frame)
        truth = [list(x.replace(' ', '')) for x in item.get('letters', [])]
        if truth and (not 8 <= len(truth) <= 16 or not 8 <= len(truth[0]) <= 16 or any(len(x) != len(truth[0]) for x in truth)):
            raise ValueError(f'Invalid labeled dimensions for {path}')
        mat = app.voter.mat if app.voter else None
        correct = 0
        if truth and mat and (len(truth), len(truth[0])) == (len(mat),len(mat[0])):
            correct = sum(a == b for want, got in zip(truth, mat) for a, b in zip(want, got))
        expected = set(item.get('present', []))
        exact = {h.word for h in app.hits if not h.doubtful}
        doubtful = {h.word for h in app.hits if h.doubtful} - exact
        target = np.asarray(item.get('corners', []), dtype=np.float32)
        ce = None
        if target.shape == (4,2) and app.last_projected_corners is not None:
            pose = app.last_projected_corners
            ce = round(float(np.linalg.norm(align_corners(target, pose)-pose, axis=1).mean()), 3)
        rows.append({'image':item['image'], 'condition':item.get('condition',''), 'grid_detected':app.grid is not None,
            'rows':app.grid.rows if app.grid else None, 'cols':app.grid.cols if app.grid else None,
            'letter_accuracy_pct':round(100*correct/sum(map(len,truth)),2) if truth else None,
            'exact_expected_found':len(exact & expected), 'expected':len(expected),
            'wrong_exact':' '.join(sorted(exact-expected)), 'doubtful':' '.join(sorted(doubtful)),
            'corner_error_px':ce})
        write_image(out/f'graded_{i:02d}.jpg', view)
        app.src.release()
    with (out/'capture_scores.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    result = {'measurement':'offline individually annotated still frames; no live FPS', 'captures':rows}
    (out/'capture_scores.json').write_text(json.dumps(result,ensure_ascii=False,indent=2), encoding='utf-8')
    return result


def run_holdout(out_dir):
    """Compare matched/previously unseen glyph shapes, without fitting to either dataset."""
    from PIL import Image, ImageDraw, ImageFont
    fonts = [('/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf','NotoSerif-Regular.ttf'),
        ('/usr/share/fonts/truetype/noto/NotoSans-CondensedBold.ttf','NotoSans-CondensedBold.ttf'),
        ('/usr/share/fonts/truetype/dejavu/DejaVuSerifCondensed-BoldItalic.ttf','DejaVuSerifCondensed-BoldItalic.ttf'),
        ('/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf','NotoSansMono-Bold.ttf')]
    out = Path(out_dir)
    out.mkdir(exist_ok=True, parents=True)
    cases, errors, skipped = [], [], []
    for j, options in enumerate(fonts):
        font = None
        name = options[-1]
        if name in FONT_FILES_EN:
            raise RuntimeError('Hold-out font unexpectedly appears in the template bank.')
        for path in options:
            try:
                font = ImageFont.truetype(path, 40)
                break
            except OSError:
                pass
        if font is None:
            skipped.append(name)
            continue
        g = Image.new('L',(13*56,2*56),248)
        draw = ImageDraw.Draw(g)
        for k, ch in enumerate(ENGLISH_26):
            rr,cc=divmod(k,13)
            left,top,right,bottom=draw.textbbox((0,0),ch,font=font)
            draw.text((cc*56+(56-right+left)/2-left,rr*56+(56-bottom+top)/2-top),ch,font=font,fill=18)
        f = np.asarray(g)
        for label, changed in [('clean',f), ('noise_blur',add_motion_blur(add_gaussian_noise(f,16,100+j),5,13))]:
            with_features, conf, top3 = read_canvas(changed,2,13,56,use_secondary_features=True)
            raw, _, _ = read_canvas(changed,2,13,56,use_secondary_features=False)
            n_on = n_off = 0
            for k,ch in enumerate(ENGLISH_26):
                rr, cc = divmod(k,13)
                got = with_features[rr][cc]
                raw_ch = raw[rr][cc]
                n_on += got==ch
                n_off += raw_ch==ch
                if got != ch:
                    errors.append({'font':name, 'condition':label, 'true':ch,'predicted':got,'raw_template':raw_ch,
                        'confidence':round(conf[rr][cc],4), 'candidates':top3[rr][cc]})
            cases.append({'font':name,'condition':label,'glyphs':26,'correct_with_features':n_on, 'correct_raw':n_off})
    result = {'data_origin':'synthetic glyphs rendered using font faces excluded from the template bank',
              'skipped_unavailable_fonts':skipped,'cases':cases,'errors':errors}
    (out/'heldout_fonts.json').write_text(json.dumps(result,indent=2), encoding='utf-8')
    with (out/'heldout_fonts.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['font','condition','glyphs','correct_with_features','correct_raw']); w.writeheader(); w.writerows(cases)
    return {'cases':len(cases), 'glyphs':sum(x['glyphs'] for x in cases),
            'correct_with_features':sum(x['correct_with_features'] for x in cases),
            'correct_raw':sum(x['correct_raw'] for x in cases), 'logged_errors':len(errors), 'skipped_unavailable_fonts':skipped}
