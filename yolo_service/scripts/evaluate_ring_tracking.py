"""Replay independent trajectories with the unified model and current ring tracker."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Results

from app.core.timing import StageTimings
from app.core.config import UNIFIED_MODEL, UNIFIED_CLASS_NAMES
from app.services.detection import class_ids_by_name
from app.services.object_tracking import parse_track_objects, track_class_ids
from app.services.ring_tracking import LOW_CONF, RingByteTracker

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def percentile(values, q):
    return round(float(np.percentile(values, q)), 3) if values else None


def color(identity):
    hue = (identity * 47) % 180
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


def text(image, label, point, color_value, scale, thickness):
    x, y = point
    (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = max(0, min(x, image.shape[1] - width - 5))
    y = max(height + 5, min(y, image.shape[0] - baseline - 3))
    cv2.rectangle(image, (x, y - height - 5), (x + width + 5, y + baseline + 3), (15, 15, 15), -1)
    cv2.putText(image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color_value, thickness, cv2.LINE_AA)


def annotate(image, data, objects, group_index, frame_index, total_frames):
    image = image.copy()
    scale = max(0.7, image.shape[1] / 1500)
    thickness = max(2, round(scale))
    for obj in objects:
        a = tuple(round(obj[k]) for k in ('x1', 'y1'))
        b = tuple(round(obj[k]) for k in ('x2', 'y2'))
        bolt = obj['kind'].startswith('bolt')
        shade = (80, 210, 80) if bolt else (160, 160, 160)
        cv2.rectangle(image, a, b, shade, thickness)
        if bolt:
            text(image, 'B', (a[0], a[1] - 8), shade, scale * .7, thickness)
    circle = data['circle']
    if circle:
        center = tuple(round(circle[k]) for k in ('circle_center_x', 'circle_center_y'))
        cv2.circle(image, center, round(circle['radius']), (0, 200, 255), thickness, cv2.LINE_AA)
        cv2.drawMarker(image, center, (0, 200, 255), cv2.MARKER_CROSS, round(16 * scale), thickness)
    for hole in data['holes']:
        center = round(hole['center_x']), round(hole['center_y'])
        shade = (160, 160, 160) if hole['missing'] else color(hole['hole_id'])
        label = f"H{hole['hole_id']}" + (' MISS' if hole['missing'] else '')
        cv2.drawMarker(image, center, shade, cv2.MARKER_TILTED_CROSS if hole['missing'] else cv2.MARKER_CROSS, round(16 * scale), thickness)
        text(image, label, (center[0] + round(10 * scale), center[1] - round(10 * scale)), shade, scale * .95, thickness + 1)
    visible = sum(not h['missing'] for h in data['holes'])
    missing = sum(h['missing'] for h in data['holes'])
    label = f"T{group_index} F{frame_index:02d}/{total_frames} | visible={visible} missing={missing} | " + ('CIRCLE' if circle else 'NEAREST / NO CIRCLE')
    text(image, label, (round(12 * scale), round(40 * scale)), (255, 255, 255), scale * .7, thickness)
    if image.shape[1] > 1920:
        image = cv2.resize(image, (1920, round(1920 * image.shape[0] / image.shape[1])))
    return image


def save_sheet(previews, labels, path):
    width, height = 480, 300
    columns = min(4, len(previews))
    sheet = Image.new('RGB', (columns * width, math.ceil(len(previews) / columns) * height), '#202020')
    draw = ImageDraw.Draw(sheet)
    for index, preview in enumerate(previews):
        preview = preview.copy()
        preview.thumbnail((width - 8, height - 28))
        x, y = (index % columns) * width, (index // columns) * height
        sheet.paste(preview, (x + 4, y + 25))
        draw.text((x + 5, y + 6), labels[index], fill='white')
    sheet.save(path, quality=91)


def summarize(records, size, final_tracker):
    rows = [r['tracking'][str(size)] for r in records if 'error' not in r]
    visible_ids = {h['hole_id'] for r in rows for h in r['holes'] if not h['missing']}
    high_counts = [r['high_hole_candidates'] for r in rows]
    visible_counts = [sum(not h['missing'] for h in r['holes']) for r in rows]
    return {
        'hole_size': size,
        'processed_frames': len(rows),
        'frames_with_candidates': sum(bool(r['candidates']) for r in rows),
        'circle_frames': sum(r['circle'] is not None for r in rows),
        'no_circle_frames': sum(r['circle'] is None for r in rows),
        'frames_with_visible_holes': sum(n > 0 for n in visible_counts),
        'frames_with_missing_holes': sum(any(h['missing'] for h in r['holes']) for r in rows),
        'frames_with_unreturned_high_holes': sum(r['unreturned_high_holes'] > 0 for r in rows),
        'unreturned_high_hole_observations': sum(r['unreturned_high_holes'] for r in rows),
        'frames_with_low_conf_rescue': sum(any(not h['missing'] and h['conf'] < .5 for h in r['holes']) for r in rows),
        'visible_holes_min': min(visible_counts, default=0),
        'visible_holes_max': max(visible_counts, default=0),
        'visible_holes_mean': round(float(np.mean(visible_counts)), 3) if rows else 0,
        'high_hole_candidates_min': min(high_counts, default=0),
        'high_hole_candidates_max': max(high_counts, default=0),
        'unique_visible_ids': sorted(visible_ids),
        'first_frame_visible_ids': [h['hole_id'] for h in rows[0]['holes'] if not h['missing']] if rows else [],
        'last_frame_visible_ids': [h['hole_id'] for h in rows[-1]['holes'] if not h['missing']] if rows else [],
        'first_frame_template_slots': rows[0]['template_slots'] if rows else 0,
        'final_template_slots': len(final_tracker._slots),
        'template_growth_frames': [i + 1 for i, row in enumerate(rows) if i > 0 and row['template_slots'] > rows[i - 1]['template_slots']],
        'review_frames': [i + 1 for i, row in enumerate(rows) if row['review_flags']],
        'tracker_ms_p50': percentile([r['tracking_ms'] for r in rows], 50),
        'tracker_ms_p95': percentile([r['tracking_ms'] for r in rows], 95),
    }


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=UNIFIED_MODEL.path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--conf', type=float, default=.5)
    parser.add_argument('--baseline', type=Path, help='Previous output directory for a like-for-like comparison')
    parser.add_argument('--reuse-detections', type=Path, help='Replay recorded detector outputs with original images')
    args = parser.parse_args()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip()
    if not 0 <= args.conf <= 1:
        parser.error('conf must be between 0 and 1')
    args.out.mkdir(parents=True, exist_ok=True)
    groups = []
    for folder in sorted(p for p in args.dataset.rglob('*') if p.is_dir()):
        images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
        raw = [p for p in images if not p.stem.lower().endswith('_detected')]
        if raw:
            groups.append((folder, raw, [p for p in images if p not in raw]))
    cache_config, cached_rows = None, {}
    if args.reuse_detections:
        cache_config = json.loads((args.reuse_detections / 'run_config.json').read_text(encoding='utf-8'))
        model_names = {int(k): v for k,v in cache_config['model_names'].items()}
        model_hash = cache_config['model_sha256']
        if args.model.is_file() and hashlib.sha256(args.model.read_bytes()).hexdigest() != model_hash:
            raise ValueError('The supplied model differs from the detection cache')
        for group in cache_config['trajectories']:
            rows = [json.loads(line) for line in (args.reuse_detections / group['name'] / 'frames.jsonl').read_text(encoding='utf-8').splitlines()]
            cached_rows[group['name']] = {row['file']: row for row in rows}
        model = None
    else:
        if not args.model.is_file():
            parser.error(f'Model file not found: {args.model}; use --reuse-detections for a recorded replay')
        model = YOLO(str(args.model))
        if model.task != 'detect':
            raise ValueError('The supplied model is not a detection model')
        model_names = model.names
        model_hash = hashlib.sha256(args.model.read_bytes()).hexdigest()
    for size in (7, 11):
        track_class_ids(model_names, size)
    by_name = class_ids_by_name(model_names)
    if len(by_name) != len(model_names) or set(by_name) != set(UNIFIED_CLASS_NAMES):
        raise ValueError('The unified model must contain all eight distinct business classes')
    candidate_conf = min(args.conf, LOW_CONF)
    # Warm up separately; the measured replay excludes first-call model setup.
    first_image = cv2.imdecode(np.fromfile(groups[0][1][0], np.uint8), cv2.IMREAD_COLOR)
    if model is not None:
        model.predict(source=first_image, conf=candidate_conf, imgsz=UNIFIED_MODEL.image_size, verbose=False)
    config = {
        'started_at': datetime.now().astimezone().isoformat(),
        'branch': branch,
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'dataset': str(args.dataset.resolve()), 'model': str(args.model.resolve()),
        'model_sha256': model_hash,
        'model_names': model_names, 'conf': args.conf, 'candidate_conf': candidate_conf,
        'model_key': UNIFIED_MODEL.key,
        'model_inference': 'cached detections; no new YOLO inference' if model is None else 'fresh YOLO inference',
        'detection_cache': str(args.reuse_detections.resolve()) if args.reuse_detections else None,
        'imgsz': UNIFIED_MODEL.image_size, 'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'versions': {name: importlib.metadata.version(name) for name in ('ultralytics', 'torch', 'numpy', 'scipy', 'opencv-python')},
        'pipeline': 'YOLO -> parse_track_objects -> robust ring geometry + appearance motion + RingByteTracker',
        'source_sha256': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
            'app/services/ring_tracking.py', 'app/services/ring_geometry.py', 'app/services/ring_motion.py',
            'app/api/routers/tracking.py', 'scripts/evaluate_ring_tracking.py')},
        'primary_hole_size': 11, 'auxiliary_hole_size': 7,
        'order': 'lexicographic filename order; timestamp names; state reset for every directory and hole size',
        'timing': 'decode + primary tracking; predict_ms=0 for cached replay; otherwise one shared inference per image; no HTTP or visualization cost',
        'identity_ground_truth': False,
        'metric_limit': 'No manual identity annotations: ID switches, IDF1, MOTA, detection accuracy and true identity retention are not measured.',
        'gif_playback': 'fixed 500 ms per frame; frame-order replay, not acquisition-time playback',
        'input_frames': sum(len(raw) for _, raw, _ in groups),
        'excluded_detected_images': sum(len(excluded) for _, _, excluded in groups),
        'trajectories': [{'name': folder.relative_to(args.dataset).as_posix(), 'frames': [p.name for p in raw], 'excluded': [p.name for p in excluded]} for folder, raw, excluded in groups],
    }
    if cache_config:
        for key in ('conf', 'candidate_conf', 'imgsz', 'trajectories'):
            if config[key] != cache_config[key]:
                raise ValueError(f'Detection cache input differs: {key}')
    dump(args.out / 'run_config.json', config)
    summary, all_records, review_examples = [], [], []
    for gi, (folder, frames, excluded) in enumerate(groups, 1):
        group_name = folder.relative_to(args.dataset).as_posix()
        destination = args.out / folder.relative_to(args.dataset)
        (destination / 'frames_hole11').mkdir(parents=True, exist_ok=True)
        trackers = {size: RingByteTracker() for size in (7, 11)}
        records, previews, gif_frames = [], [], []
        labels = []
        jsonl = (destination / 'frames.jsonl').open('w', encoding='utf-8')
        print(f'START {group_name}: {len(frames)} original frames', flush=True)
        try:
            for fi, path in enumerate(frames, 1):
                record = {'trajectory': group_name, 'frame': fi, 'file': path.name, 'source': str(path)}
                try:
                    decode_started = perf_counter()
                    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError('Image decoding failed')
                    record['decode_ms'] = round((perf_counter() - decode_started) * 1000, 3)
                    record['image_size'] = {'width': image.shape[1], 'height': image.shape[0]}
                    started = perf_counter()
                    if model is not None:
                        result = model.predict(source=image, conf=candidate_conf, imgsz=UNIFIED_MODEL.image_size, verbose=False)[0]
                        record['predict_ms'] = round((perf_counter() - started) * 1000, 3)
                    else:
                        cached = cached_rows[group_name][path.name]
                        boxes = torch.tensor([d['bbox'] + [d['conf'], d['class_id']] for d in cached['detections']], dtype=torch.float32).reshape(-1, 6)
                        result = Results(orig_img=image, path=str(path), names=model_names, boxes=boxes)
                        result.speed = cached['yolo_speed_ms']
                        record['predict_ms'] = 0.0
                        record['cached_original_predict_ms'] = cached['predict_ms']
                    record['yolo_speed_ms'] = result.speed
                    raw_boxes = result.boxes.data.detach().cpu().numpy().tolist()
                    record['detections'] = [{'bbox': box[:4], 'conf': box[4], 'class_id': int(box[5]), 'class_name': result.names[int(box[5])]} for box in raw_boxes]
                    record['tracking'] = {}
                    primary_objects = []
                    for size, tracker in trackers.items():
                        timings = StageTimings()
                        track_started = perf_counter()
                        objects = parse_track_objects(result, candidate_conf, hole_size=size, timings=timings)
                        prior_pose = tracker._pose
                        holes, bolts, circle = tracker.update_frame(objects, image.shape[1], image.shape[0], args.conf,
                                                                    bolt_kind=f'bolt{size}', timings=timings, image=image)
                        tracking_ms = round((perf_counter() - track_started) * 1000, 3)
                        high_holes = [obj for obj in objects if obj['kind'] == f'hole{size}' and obj['conf'] >= args.conf]
                        returned_centers = np.array([[h['center_x'], h['center_y']] for h in holes if not h['missing']]).reshape(-1, 2)
                        unreturned = int(sum(not len(returned_centers) or np.linalg.norm(returned_centers - [obj['center_x'], obj['center_y']], axis=1).min() > 1 for obj in high_holes))
                        flags = []
                        if unreturned:
                            flags.append('high_conf_hole_without_visible_response')
                        if objects and circle is None:
                            flags.append('no_response_circle')
                        if fi > 1 and prior_pose is tracker._pose and len(objects) >= 3:
                            flags.append('pose_not_refreshed')
                        if len(tracker._slots) > (8 if size == 11 else 12):
                            flags.append('template_exceeds_nominal_ring_count')
                        pose = tracker._pose
                        row = {'holes': holes, 'bolts': bolts, 'circle': circle, 'candidates': objects,
                               'high_hole_candidates': len(high_holes), 'unreturned_high_holes': unreturned,
                               'template_slots': len(tracker._slots), 'pose_refreshed': pose is not None and pose is not prior_pose,
                               'pose': None if pose is None else {'center': pose.center.tolist(), 'radius': float(pose.radius), 'rotation_deg': float(np.rad2deg(pose.angle))},
                               'tracking_ms': tracking_ms, 'timings_ms': dict(timings), 'review_flags': flags,
                               'diagnostics': tracker.diagnostics}
                        record['tracking'][str(size)] = row
                        if size == 11:
                            primary_objects = objects
                    record['pipeline_ms'] = round(record['decode_ms'] + record['predict_ms'] + record['tracking']['11']['tracking_ms'], 3)
                    annotated = annotate(image, record['tracking']['11'], primary_objects, gi, fi, len(frames))
                    image_path = destination / 'frames_hole11' / f'{fi:03d}_{path.stem}.jpg'
                    ok, encoded = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if not ok:
                        raise RuntimeError('JPEG encoding failed')
                    encoded.tofile(image_path)
                    preview = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
                    preview.thumbnail((960, 540))
                    gif_frames.append(preview.copy())
                    small = preview.copy()
                    small.thumbnail((480, 270))
                    previews.append(small)
                    labels.append(f'F{fi:02d} | IDs ' + ','.join(str(h['hole_id']) for h in record['tracking']['11']['holes'] if not h['missing']))
                    if record['tracking']['11']['review_flags']:
                        review_examples.append((small.copy(), f'T{gi} F{fi:02d} review'))
                except Exception as exc:
                    import traceback
                    record['error'] = f'{type(exc).__name__}: {exc}'
                    record['traceback'] = traceback.format_exc()
                    print(f'ERROR {group_name} frame {fi}: {record["error"]}', flush=True)
                jsonl.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                jsonl.flush()
                records.append(record)
                if fi % 5 == 0 or fi == len(frames):
                    print(f'PROGRESS {group_name}: {fi}/{len(frames)}', flush=True)
        finally:
            jsonl.close()
        if previews:
            save_sheet(previews, labels, destination / 'contact_sheet.jpg')
            gif_frames[0].save(destination / 'replay_hole11.gif', save_all=True, append_images=gif_frames[1:], duration=500, loop=0, optimize=False)
        group_summary = {'trajectory': group_name, 'frames': len(frames), 'excluded_detected_images': len(excluded),
                         'errors': sum('error' in r for r in records),
                         'predict_ms_p50': percentile([r['predict_ms'] for r in records if 'predict_ms' in r], 50),
                         'predict_ms_p95': percentile([r['predict_ms'] for r in records if 'predict_ms' in r], 95),
                         'pipeline_ms_p50': percentile([r['pipeline_ms'] for r in records if 'pipeline_ms' in r], 50),
                         'tracking': {str(size): summarize(records, size, tracker) for size, tracker in trackers.items()}}
        dump(destination / 'summary.json', group_summary)
        summary.append(group_summary)
        all_records.extend(records)
        print('DONE ' + json.dumps(group_summary, ensure_ascii=False), flush=True)
    dump(args.out / 'summary.json', summary)
    aggregate = {'trajectories': len(groups), 'frames': len(all_records), 'excluded_detected_images': config['excluded_detected_images'],
                 'errors': sum('error' in r for r in all_records),
                 'predict_ms_p50': percentile([r['predict_ms'] for r in all_records if 'predict_ms' in r], 50),
                 'predict_ms_p95': percentile([r['predict_ms'] for r in all_records if 'predict_ms' in r], 95),
                 'pipeline_ms_p50': percentile([r['pipeline_ms'] for r in all_records if 'pipeline_ms' in r], 50),
                 'pipeline_ms_p95': percentile([r['pipeline_ms'] for r in all_records if 'pipeline_ms' in r], 95),
                 'circle_frames_hole11': sum(g['tracking']['11']['circle_frames'] for g in summary),
                 'missing_frames_hole11': sum(g['tracking']['11']['frames_with_missing_holes'] for g in summary),
                 'unreturned_high_hole_frames_hole11': sum(g['tracking']['11']['frames_with_unreturned_high_holes'] for g in summary)}
    dump(args.out / 'aggregate.json', aggregate)
    if args.baseline:
        baseline_config = json.loads((args.baseline / 'run_config.json').read_text(encoding='utf-8'))
        for key in ('model_sha256', 'conf', 'candidate_conf', 'imgsz', 'trajectories'):
            if config[key] != baseline_config[key]:
                raise ValueError(f'Comparison input differs: {key}')
        previous = {g['trajectory']: g for g in json.loads((args.baseline / 'summary.json').read_text(encoding='utf-8'))}
        comparisons = []
        for group in summary:
            old, new = previous[group['trajectory']]['tracking']['11'], group['tracking']['11']
            comparisons.append({'trajectory': group['trajectory'], 'frames': group['frames'], **{
                name: {'before': old[name], 'after': new[name]} for name in (
                    'frames_with_visible_holes', 'circle_frames', 'frames_with_unreturned_high_holes',
                    'first_frame_template_slots', 'final_template_slots', 'unique_visible_ids')}})
        dump(args.out / 'comparison.json', comparisons)
    if review_examples:
        save_sheet([p for p, _ in review_examples], [t for _, t in review_examples], args.out / 'review_frames.jpg')
    config['finished_at'] = datetime.now().astimezone().isoformat()
    dump(args.out / 'run_config.json', config)
    print('ALL_DONE ' + json.dumps(aggregate, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
