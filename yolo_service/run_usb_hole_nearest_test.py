"""测试 usb_hole7 / usb_hole11「目标孔追踪」接口（返回离图像中心最近的孔中心）。

直接调用真实端点的处理函数，逐图可视化返回结果并统计，输出到指定目录。

用法示例::

    python run_usb_hole_nearest_test.py \
        --model-key usb_hole7 \
        --images /path/to/hole7/images \
        --out runs/hole7_nearest_vis --conf 0.5
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from app.api.routers.target_track import usb_hole11_nearest_hole, usb_hole7_nearest_hole
from app.core.config import UNIFIED_MODEL
from app.services.model_manager import ModelManager

_ENDPOINTS = {
    "usb_hole7": usb_hole7_nearest_hole,
    "usb_hole11": usb_hole11_nearest_hole,
}
_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _draw(image: np.ndarray, hole, dist, model_key: str) -> np.ndarray:
    h, w = image.shape[:2]
    scale = max(0.5, w / 1600.0)
    thickness = max(1, int(round(scale)))
    cx, cy = w / 2.0, h / 2.0

    # 图像中心十字
    cv2.drawMarker(
        image, (int(cx), int(cy)), (0, 255, 255),
        cv2.MARKER_CROSS, int(30 * scale), thickness,
    )

    if hole is not None:
        x, y = int(hole["center_x"]), int(hole["center_y"])
        cv2.line(image, (int(cx), int(cy)), (x, y), (0, 200, 255), thickness)
        cv2.circle(image, (x, y), int(8 * scale), (0, 0, 255), -1)
        cv2.putText(
            image,
            f'({x},{y}) c={hole["conf"]:.2f} d={dist:.0f}',
            (x + int(10 * scale), y - int(10 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (0, 0, 255), thickness, cv2.LINE_AA,
        )
        header = f"{model_key} | nearest-hole | d={dist:.1f}px"
    else:
        header = f"{model_key} | nearest-hole | no detection"

    cv2.putText(
        image, header, (int(14 * scale), int(34 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, (0, 255, 0), thickness + 1, cv2.LINE_AA,
    )
    return image


async def _run(model_key: str, images_dir: Path, out_dir: Path, conf: float) -> dict:
    manager = ModelManager()
    manager.load(UNIFIED_MODEL.key)
    endpoint = _ENDPOINTS[model_key]

    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in _EXTS)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{model_key}] 共 {len(images)} 张图片")

    details = []
    dists = []
    for path in images:
        image = cv2.imread(str(path))
        resp = await endpoint(image=image, conf=conf, manager=manager)
        hole = resp.data["hole"] if resp.data else None

        dist = None
        if hole is not None:
            cx, cy = image.shape[1] / 2.0, image.shape[0] / 2.0
            dist = float(np.hypot(hole["center_x"] - cx, hole["center_y"] - cy))
            dists.append(dist)

        _draw(image, hole, dist, model_key)
        cv2.imwrite(str(out_dir / f"{path.stem}.jpg"), image)
        details.append({"file": path.name, "hole": hole, "dist_to_center": dist})

    summary = {
        "model": UNIFIED_MODEL.filename,
        "class": model_key.removeprefix("usb_"),
        "images": len(images),
        "detected": len(dists),
        "missed": len(images) - len(dists),
        "dist_px": {
            "min": round(min(dists), 2) if dists else None,
            "max": round(max(dists), 2) if dists else None,
            "mean": round(float(np.mean(dists)), 2) if dists else None,
        },
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "details.jsonl").write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in details), encoding="utf-8"
    )
    print(
        f"[{model_key}] detected={summary['detected']} missed={summary['missed']} "
        f"dist(px) min/mean/max={summary['dist_px']['min']}/"
        f"{summary['dist_px']['mean']}/{summary['dist_px']['max']}"
    )
    print(f"[{model_key}] 可视化输出: {out_dir.resolve()}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="测试目标孔追踪接口（最近孔中心）")
    parser.add_argument("--model-key", choices=list(_ENDPOINTS), required=True, help="选择 7 号或 11 号孔接口")
    parser.add_argument("--images", type=Path, required=True, help="图片目录")
    parser.add_argument("--out", type=Path, required=True, help="可视化输出目录")
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值")
    args = parser.parse_args()

    asyncio.run(_run(args.model_key, args.images, args.out, args.conf))


if __name__ == "__main__":
    main()
