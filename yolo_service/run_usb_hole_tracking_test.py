"""按 N 张一组测试 usb 螺孔追踪，并把结果可视化到图片。

每组图片视为一次连续运动中的间断拍摄，组内共用一个 ``HoleTracker``，
组间相互独立（相当于每组是一个新工件）。
此脚本保留旧版几何追踪评估；当前生产追踪回放请用 scripts/hole_track_dataset_test.py。

用法示例::

    python run_usb_hole_tracking_test.py \
        --images /path/to/images \
        --model models/detectAll.pt \
        --out runs/hole11_track_vis \
        --group-size 50 --conf 0.5

可视化结果保存到 ``--out/group_XX/`` 目录，另输出 ``summary.json``。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from app.core.config import UNIFIED_MODEL
from app.services.detection import fit_circle, parse_holes
from app.services.tracking import HoleTracker

_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _color(hole_id: int) -> tuple[int, int, int]:
    """按 hole_id 生成稳定的 BGR 颜色。"""
    hue = (hole_id * 47) % 180
    bgr = cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _draw(image: np.ndarray, tracked, circle, group_idx: int, frame_idx: int) -> np.ndarray:
    w = image.shape[1]
    scale = max(0.5, w / 1600.0)
    thickness = max(1, int(round(scale)))

    if circle is not None:
        cx, cy, r = circle
        cv2.circle(image, (int(cx), int(cy)), int(r), (0, 200, 255), thickness)
        cv2.circle(image, (int(cx), int(cy)), thickness, (0, 200, 255), -1)

    for hole in tracked:
        x, y = int(hole["center_x"]), int(hole["center_y"])
        if hole["missing"]:
            cv2.drawMarker(
                image, (x, y), (128, 128, 128),
                cv2.MARKER_TILTED_CROSS, int(16 * scale), thickness,
            )
            label, lcolor = f"{hole['hole_id']} miss", (128, 128, 128)
        else:
            color = _color(hole["hole_id"])
            cv2.circle(image, (x, y), int(6 * scale), color, -1)
            label, lcolor = str(hole["hole_id"]), color
        cv2.putText(
            image, label, (x + int(8 * scale), y - int(8 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, lcolor, thickness, cv2.LINE_AA,
        )

    visible = sum(1 for h in tracked if not h["missing"])
    mode = "circle" if circle is not None else "nearest-center"
    header = f"group {group_idx} | frame {frame_idx} | {mode} | holes {visible}/{len(tracked)}"
    cv2.putText(
        image, header, (int(14 * scale), int(34 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, (0, 255, 0), thickness + 1, cv2.LINE_AA,
    )
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description="usb 螺孔追踪批量测试与可视化")
    parser.add_argument("--images", type=Path, required=True, help="图片目录")
    parser.add_argument("--model", type=Path, default=UNIFIED_MODEL.path, help="八类别 YOLO 权重路径")
    parser.add_argument("--hole-size", type=int, choices=(7, 11), default=11)
    parser.add_argument("--out", type=Path, required=True, help="可视化输出目录")
    parser.add_argument("--group-size", type=int, default=50, help="每组图片数")
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值")
    args = parser.parse_args()

    images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in _EXTS)
    groups = [images[i : i + args.group_size] for i in range(0, len(images), args.group_size)]
    print(f"共 {len(images)} 张图片 -> {len(groups)} 组，每组 {args.group_size} 张")

    model = YOLO(str(args.model))
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    details = []

    for gi, group in enumerate(groups, 1):
        tracker = HoleTracker()
        gdir = args.out / f"group_{gi:02d}"
        gdir.mkdir(parents=True, exist_ok=True)
        seen_ids: set[int] = set()
        hole_counts = []

        for fi, path in enumerate(group, 1):
            image = cv2.imread(str(path))
            result = model.predict(source=str(path), conf=args.conf, imgsz=UNIFIED_MODEL.image_size, verbose=False)[0]
            holes, point_set = parse_holes(result, args.conf, class_name=f"hole{args.hole_size}")

            circle = None
            if len(point_set) >= 3:
                cx, cy, r = fit_circle(point_set)
                if cx is not None:
                    circle = (cx, cy, r)

            if circle is not None:
                tracked = tracker.update(holes, circle[0], circle[1])
            else:
                # 孔数不足：只追踪离图像中心最近的孔
                tracked = tracker.update_nearest(holes, image.shape[1], image.shape[0])
            seen_ids.update(h["hole_id"] for h in tracked)
            hole_counts.append(len(point_set))
            details.append(
                {
                    "group": gi,
                    "frame": fi,
                    "file": path.name,
                    "mode": "circle" if circle is not None else "nearest",
                    "n_holes": len(holes),
                    "n_points": len(point_set),
                    "ids": [h["hole_id"] for h in tracked],
                }
            )

            _draw(image, tracked, circle, gi, fi)
            cv2.imwrite(str(gdir / path.name), image)

        avg_holes = round(float(np.mean(hole_counts)), 2) if hole_counts else 0.0
        summary.append(
            {
                "group": gi,
                "frames": len(group),
                "max_id": max(seen_ids) if seen_ids else 0,
                "unique_ids": len(seen_ids),
                "avg_holes": avg_holes,
                "min_holes": int(np.min(hole_counts)) if hole_counts else 0,
            }
        )
        print(
            f"group {gi}: frames={len(group)} unique_ids={len(seen_ids)} "
            f"avg_holes={avg_holes} min_holes={summary[-1]['min_holes']}"
        )

    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out / "details.jsonl").write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in details), encoding="utf-8"
    )
    print(f"可视化结果已保存到: {args.out.resolve()}")


if __name__ == "__main__":
    main()
