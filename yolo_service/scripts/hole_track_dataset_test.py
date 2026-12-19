"""Replay the current all_data + RingByteTracker pipeline on ordered image sequences.

A dataset is a sequence directory or a root containing sequence subdirectories.
Annotated overlays (*_detected) are skipped. No resizing or assumed image size.
Optional identity annotations: {group: {filename: [{object_id, hole_size,
kind, center_x, center_y}]}}. Entries describe visible ground-truth objects.
Without annotations, ID correctness and true recovery accuracy remain unknown.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from app.core.config import UNIFIED_MODEL
from app.core.timing import StageTimings, timing_context
from app.services.object_tracking import parse_track_objects, track_class_ids
from app.services.ring_tracking import LOW_CONF, RingByteTracker

_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SCHEMA_VERSION = 2


def sequence_frames(directory):
    return sorted(p for p in directory.iterdir() if p.is_file()
                  and p.suffix.lower() in _EXTS and not p.stem.lower().endswith("_detected"))


def timing_summary(rows):
    keys = sorted({k for row in rows for k in row["timings_ms"]})
    return {key: {"samples": len(values), "p50": float(np.percentile(values, 50)),
                  "p95": float(np.percentile(values, 95)), "max": max(values)}
            for key in keys
            if (values := [row["timings_ms"][key] for row in rows if key in row["timings_ms"]])}


def identity_metrics(holes, labels, hole_size, history, distance):
    """Ground-truth distance assignment; persistent physical IDs are required."""
    truth = [obj for obj in labels if obj["hole_size"] == hole_size
             and obj["kind"] == f"hole{hole_size}"]
    visible = [h for h in holes if not h["missing"]]
    ids = [str(obj["object_id"]) for obj in truth]
    if len(set(ids)) != len(ids):
        raise ValueError("同帧人工 object_id 必须唯一")
    matched = switches = 0
    if truth and visible:
        gt = np.array([[obj["center_x"], obj["center_y"]] for obj in truth])
        pred = np.array([[h["center_x"], h["center_y"]] for h in visible])
        costs = np.linalg.norm(gt[:, None] - pred, axis=2)
        # Dummy columns permit unmatched GT and maximize valid match count first.
        penalty = (len(truth) + 1) * distance
        augmented = np.full((len(truth), len(visible) + len(truth)), penalty)
        augmented[:, :len(visible)] = np.where(costs <= distance, costs, 2 * penalty)
        rows, cols = linear_sum_assignment(augmented)
        for i, j in zip(rows, cols):
            if j >= len(visible):
                continue
            physical = str(truth[i]["object_id"])
            public = visible[j]["hole_id"]
            switches += physical in history and history[physical] != public
            history[physical] = public
            matched += 1
    return {"visible_gt_holes": len(truth), "matched_gt_holes": matched,
            "id_switches": int(switches)}


def draw_frame(image, row):
    for obj in row["objects"]:
        x, y = round(obj["center_x"]), round(obj["center_y"])
        cv2.circle(image, (x, y), 5, (255, 0, 255) if obj["kind"].startswith("bolt") else (0, 200, 0), 2)
    for hole in row["holes"]:
        x, y = round(hole["center_x"]), round(hole["center_y"])
        color = (128, 128, 128) if hole["missing"] else (0, 255, 255)
        cv2.putText(image, f"#{hole['hole_id']}" + (" missing" if hole["missing"] else ""),
                    (x, y), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
    if row["circle"]:
        c = row["circle"]
        cv2.circle(image, (round(c["circle_center_x"]), round(c["circle_center_y"])),
                   round(c["radius"]), (0, 200, 255), 1)
    return image


def run_group(model, group_dir, group_name, out_dir, conf, draw, *, hole_size=11,
              annotations=None, gt_match_distance=30.0):
    """One fresh tracker per sequence AND size; inference/class filtering match HTTP."""
    tracker = RingByteTracker()
    details, history = [], {}
    seen_ids, previous_visible = set(), set()
    for frame, path in enumerate(sequence_frames(group_dir), 1):
        timings = StageTimings()
        with timing_context(timings):
            with timings.measure("frame_total_ms"):
                with timings.measure("image_read_decode_ms"):
                    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError(f"无法解码图片：{path}")
                with timings.measure("handler_ms"):
                    with timings.measure("yolo_predict_ms"):
                        results = model.predict(source=image, conf=min(conf, LOW_CONF),
                                                imgsz=UNIFIED_MODEL.image_size, verbose=False)
                        result = results[0] if results is not None and len(results) else None
                    speed = getattr(result, "speed", {})
                    if isinstance(speed, dict):
                        for name in ("preprocess", "inference", "postprocess"):
                            value = speed.get(name)
                            if isinstance(value, (int, float)) and np.isfinite(value) and value >= 0:
                                timings.add_ms(f"yolo_{name}_ms", float(value))
                    objects = [] if result is None else parse_track_objects(
                        result, min(conf, LOW_CONF), hole_size=hole_size, timings=timings)
                    with timings.measure("track_ms"):
                        holes, bolts, circle = tracker.update_frame(objects, image.shape[1], image.shape[0],
                            conf, bolt_kind=f"bolt{hole_size}", timings=timings, image=image)
        visible = {h["hole_id"] for h in holes if not h["missing"]}
        missing = {h["hole_id"] for h in holes if h["missing"]}
        visible_bolts = {b["bolt_id"] for b in bolts if not b["missing"]}
        missing_bolts = {b["bolt_id"] for b in bolts if b["missing"]}
        row = {"schema_version": SCHEMA_VERSION, "group": group_name, "hole_size": hole_size,
               "frame": frame, "file": path.name,
               "image_size": {"width": image.shape[1], "height": image.shape[0]},
               "n_objects": len(objects), "n_holes": sum(o["kind"] == f"hole{hole_size}" for o in objects),
               "n_bolts": sum(o["kind"] == f"bolt{hole_size}" for o in objects),
               "low_candidates": sum(o["conf"] < conf for o in objects),
               "objects": objects, "holes": holes, "bolts": bolts, "circle": circle,
               "out_visible": sorted(visible), "out_missing": sorted(missing),
               "out_visible_bolts": sorted(visible_bolts), "out_missing_bolts": sorted(missing_bolts),
               # This is a public-output event, not evidence of correct physical re-identification.
               "returning_public_ids": sorted((visible & seen_ids) - previous_visible),
               "timings_ms": timings.as_dict(), "identity_metrics": None}
        if annotations is not None and path.name in annotations:
            row["identity_metrics"] = identity_metrics(
                holes, annotations[path.name], hole_size, history, gt_match_distance)
        seen_ids |= visible
        previous_visible = visible
        details.append(row)
        if draw and out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            ok, encoded = cv2.imencode(".jpg", draw_frame(image.copy(), row))
            if not ok:
                raise ValueError(f"无法编码可视化：{path}")
            encoded.tofile(out_dir / (path.stem + ".jpg"))
    annotated = [r["identity_metrics"] for r in details if r["identity_metrics"] is not None]
    summary = {"schema_version": SCHEMA_VERSION, "group": group_name, "hole_size": hole_size,
               "frames": len(details), "frames_with_circle": sum(r["circle"] is not None for r in details),
               "frames_with_missing": sum(bool(r["out_missing"]) for r in details),
               "unique_public_hole_ids": len(seen_ids), "timings_ms": timing_summary(details),
               "identity_metrics": None}
    if annotated:
        total = sum(r["visible_gt_holes"] for r in annotated)
        matched = sum(r["matched_gt_holes"] for r in annotated)
        summary["identity_metrics"] = {"annotated_frames": len(annotated),
            "visible_gt_holes": total, "matched_gt_holes": matched,
            "visible_hole_recall": matched / total if total else None,
            "id_switches": sum(r["id_switches"] for r in annotated)}
    return details, summary


def main():
    parser = argparse.ArgumentParser(description="all_data + RingByteTracker 离线回放")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=UNIFIED_MODEL.path)
    parser.add_argument("--out", type=Path, default=Path("runs/hole_track_eval/all_data"))
    parser.add_argument("--hole-size", choices=("7", "11", "both"), default="both")
    parser.add_argument("--conf", type=float, default=.5)
    parser.add_argument("--no-draw", action="store_true")
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--gt-match-distance", type=float, default=30.)
    args = parser.parse_args()
    if not 0 <= args.conf <= 1 or not np.isfinite(args.gt_match_distance) or args.gt_match_distance <= 0:
        parser.error("conf 必须在 0~1；gt-match-distance 必须为正有限像素数")
    if not args.dataset.is_dir() or not args.model.is_file():
        parser.error("数据集目录或模型文件不存在")
    groups = [args.dataset] if sequence_frames(args.dataset) else sorted(p for p in args.dataset.iterdir() if p.is_dir() and sequence_frames(p))
    if not groups:
        parser.error("数据集没有可用原始帧")
    from ultralytics import YOLO
    model = YOLO(str(args.model))
    for size in (7, 11):
        track_class_ids(model.names, size)
    annotations = json.loads(args.annotations.read_text(encoding="utf-8")) if args.annotations else {}
    all_rows, summaries = [], []
    for group in groups:
        for size in ((7, 11) if args.hole_size == "both" else (int(args.hole_size),)):
            rows, summary = run_group(model, group, group.name,
                args.out / f"hole{size}" / group.name, args.conf, not args.no_draw,
                hole_size=size, annotations=annotations.get(group.name), gt_match_distance=args.gt_match_distance)
            all_rows.extend(rows)
            summaries.append(summary)
            print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in all_rows), encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps({"schema_version": SCHEMA_VERSION,
        "model": str(args.model.resolve()), "classes": model.names, "imgsz": UNIFIED_MODEL.image_size,
        "conf": args.conf, "candidate_conf": min(args.conf, LOW_CONF),
        "timing_scope": "offline decode + inference + tracking; excludes drawing, output writing, HTTP and locks; first inference includes warmup",
        "identity_scope": "ID switches/recall require manual physical-ID annotations; public-ID recurrence alone is not accuracy",
        "sequences": summaries}, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
