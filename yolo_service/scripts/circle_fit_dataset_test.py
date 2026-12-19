"""circle_fit 类接口真实数据集离线测试。

对两组各 4 张真实工装照片直接运行检测和拟合：

- ``POST /api/hole7_mid_on_base_circle_fit``（类别 ``hole7_on_mid``）
  数据集 ``datasets/two_classes_datasets/hole7_mid_on_base/images``
  测试图：内圈1.jpg / 内圈2.jpg / 内圈3.jpg / 内圈4.jpg
- ``POST /api/usb_hole7_on_table_circle_fit``（类别 ``hole7_on_table``）
  数据集 ``datasets/two_classes_datasets/industral_camera_hole_detect/hat_on_table/images``
  测试图：hat_on_table_image_059/068/070/074.bmp

生产路径（``app/api/routers/circle_fit.py::_run_circle_fit``）逐行一致：
YOLO 推理 -> ``parse_holes``（按目标类别名解析 ID、conf 过滤、bbox 中心）->
``build_circle_fit_data``（点数 ≥ 3 走 ``circle_fit_quality`` 居中化 Kasa 拟合
+ 残差门控）。

额外只读仪器化（不改动生产代码）：

- 记录逐孔置信度、bbox 尺寸一致性、逐孔径向残差与极角间隔（等角性）；
- 记录拟合质量门控的原始数值与裕度（residual_max vs 0.10 r）；
- 同组多帧的圆心/半径重复性（两两距离、变异系数）。

用法::

    python scripts/circle_fit_dataset_test.py --conf 0.5
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from ultralytics import YOLO

from app.core.config import UNIFIED_MODEL
from app.services.detection import build_circle_fit_data, circle_fit_quality, class_ids_by_name

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "runs/circle_fit_eval"

# 每组：接口名 / 目标类别 / 图片目录 / 图片列表；共用统一模型
GROUPS = [
    {
        "task": "hole7_mid_on_base_circle_fit",
        "key": "hole7_on_mid",
        "image_dir": "datasets/two_classes_datasets/hole7_mid_on_base/images",
        "files": ["内圈1.jpg", "内圈2.jpg", "内圈3.jpg", "内圈4.jpg"],
        "dataset": "datasets/two_classes_datasets/hole7_mid_on_base/images",
    },
    {
        "task": "usb_hole7_on_table_circle_fit",
        "key": "hole7_on_table",
        "image_dir": ("datasets/two_classes_datasets/"
                      "industral_camera_hole_detect/hat_on_table/images"),
        "files": ["hat_on_table_image_059.bmp", "hat_on_table_image_068.bmp",
                  "hat_on_table_image_070.bmp", "hat_on_table_image_074.bmp"],
        "dataset": ("datasets/two_classes_datasets/"
                    "industral_camera_hole_detect/hat_on_table/images"),
    },
]


def _circ_delta(a: float, b: float) -> float:
    """带符号圆周角差 a-b，落在 (-180, 180]。"""
    return ((a - b + 180.0) % 360.0) - 180.0


def _draw(image: np.ndarray, holes: list, fit: dict | None, quality: dict,
          header: str) -> np.ndarray:
    """可视化：检测框（绿）+ 中心（绿点）+ 拟合圆（橙）+ 圆心 + 逐孔编号。"""
    scale = max(0.5, image.shape[1] / 1600.0)
    th = max(1, int(round(scale)))

    for i, h in enumerate(sorted(holes, key=lambda x: (x["center_x"], x["center_y"])), 1):
        x, y = int(h["center_x"]), int(h["center_y"])
        cv2.rectangle(image, (int(h["x1"]), int(h["y1"])), (int(h["x2"]), int(h["y2"])),
                      (80, 220, 80), th)
        cv2.circle(image, (x, y), max(3, int(5 * scale)), (80, 220, 80), -1)
        cv2.putText(image, str(i), (x + int(8 * scale), y + int(6 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (80, 220, 80), th, cv2.LINE_AA)

    if fit is not None:
        cx, cy = int(fit["circle_center_x"]), int(fit["circle_center_y"])
        r = int(fit["radius"])
        cv2.circle(image, (cx, cy), r, (0, 200, 255), th)
        cv2.circle(image, (cx, cy), th, (0, 200, 255), -1)

    cv2.rectangle(image, (0, 0), (image.shape[1], int(52 * scale)), (30, 30, 30), -1)
    cv2.putText(image, header, (int(12 * scale), int(34 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (0, 255, 0), th, cv2.LINE_AA)
    return image


def run_one(model: YOLO, group: dict, fname: str, conf: float,
            out_dir: Path | None) -> dict:
    """单图生产回放 + 只读仪器化，返回逐帧明细。"""
    path = Path(group["image_dir"]) / fname
    # ---- 生产路径（与 _run_circle_fit 逐行一致）----
    result = model.predict(source=str(path), conf=conf, imgsz=UNIFIED_MODEL.image_size, verbose=False)[0]
    data = build_circle_fit_data(result, conf, noun="螺孔",
                                 class_id=class_ids_by_name(result.names)[group["key"]])
    holes, fit, quality = data["all_holes"], data["fit_circle"], data["fit_quality"]

    # ---- 只读仪器化 ----
    detail: dict = {
        "task": group["task"],
        "key": group["key"],
        "file": fname,
        "msg": data["msg"],
        "n_holes": len(holes),
    }
    if holes:
        confs = [h["conf"] for h in holes]
        ws = [h["x2"] - h["x1"] for h in holes]
        hs = [h["y2"] - h["y1"] for h in holes]
        detail.update(
            conf_min=round(min(confs), 3), conf_max=round(max(confs), 3),
            conf_mean=round(float(np.mean(confs)), 3),
            bbox_w_mean=round(float(np.mean(ws)), 1), bbox_w_std=round(float(np.std(ws)), 1),
            bbox_h_mean=round(float(np.mean(hs)), 1), bbox_h_std=round(float(np.std(hs)), 1),
        )
    else:
        detail.update(conf_min=None, conf_max=None, conf_mean=None,
                      bbox_w_mean=None, bbox_w_std=None,
                      bbox_h_mean=None, bbox_h_std=None)

    fit_info = {k: (round(v, 3) if isinstance(v, float) else v)
                for k, v in quality.items()}
    detail["fit"] = fit_info

    if fit is not None:
        cx, cy, r = fit["circle_center_x"], fit["circle_center_y"], fit["radius"]
        detail.update(circle_center_x=round(cx, 2), circle_center_y=round(cy, 2),
                     radius=round(r, 2))
        pts = np.array([[h["center_x"], h["center_y"]] for h in holes])
        rad = np.linalg.norm(pts - [cx, cy], axis=1)
        residual = rad - r
        order = np.argsort(np.degrees(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)) % 360.0)
        angles = np.degrees(np.arctan2(pts[order][:, 1] - cy, pts[order][:, 0] - cx)) % 360.0
        gaps = [_circ_delta(angles[(i + 1) % len(angles)], angles[i])
                for i in range(len(angles))]
        gaps = [g if g > 0 else g + 360.0 for g in gaps]
        ideal = 360.0 / len(angles)
        detail.update(
            radial_residual_px=[round(float(x), 2) for x in residual],
            radial_residual_abs_max=round(float(np.max(np.abs(residual))), 2),
            radial_residual_rms=round(float(np.sqrt(np.mean(residual ** 2))), 2),
            angular_gaps_deg=[round(float(g), 2) for g in gaps],
            angular_gap_mean=round(float(np.mean(gaps)), 2),
            angular_gap_std=round(float(np.std(gaps)), 2),
            angular_gap_ideal=round(ideal, 2),
            angular_gap_max_dev=round(float(np.max(np.abs(np.array(gaps) - ideal))), 2),
            residual_gate_px=round(0.10 * r, 2),
            residual_gate_margin=round(0.10 * r / fit_info["residual_max_px"], 1)
            if fit_info.get("residual_max_px") else None,
        )

    if out_dir is not None:
        image = cv2.imread(str(path))
        status = "fit OK" if fit is not None else f"fit rejected ({fit_info['reason'] or 'n/a'})"
        header = f"{group['key']} | {fname} | holes {len(holes)} | {status}"
        if fit is not None:
            header += f" | r={fit['radius']:.1f} | res_max={fit_info['residual_max_px']:.2f}px"
        image = _draw(image, holes, fit, fit_info, header)
        cv2.imwrite(str(out_dir / f"{path.stem}.jpg"), image,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
    return detail


def summarize(group: dict, details: list) -> dict:
    """组级汇总：拟合成功率、残差、等角性与重复性。"""
    fits = [d for d in details if d.get("fit", {}).get("valid")]
    s: dict = {
        "task": group["task"],
        "key": group["key"],
        "frames": len(details),
        "fit_ok_frames": len(fits),
        "n_holes_list": [d["n_holes"] for d in details],
    }
    if fits:
        rms = [d["fit"]["residual_rms_px"] for d in fits]
        mx = [d["fit"]["residual_max_px"] for d in fits]
        gates = [d["residual_gate_px"] for d in fits]
        s.update(
            residual_rms_max=round(max(rms), 3),
            residual_max_overall=round(max(mx), 3),
            residual_gate_min=round(min(gates), 2),
            gate_margin_min=round(min(g / m for g, m in zip(gates, mx)), 1),
            radius_mean=round(float(np.mean([d["radius"] for d in fits])), 2),
            radius_std=round(float(np.std([d["radius"] for d in fits])), 2),
            angular_gap_std_max=round(max(d["angular_gap_std"] for d in fits), 3),
            angular_gap_max_dev_max=round(max(d["angular_gap_max_dev"] for d in fits), 2),
        )
        if len(fits) >= 2:
            centers = np.array([[d["circle_center_x"], d["circle_center_y"]] for d in fits])
            dmat = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
            i, j = np.unravel_index(np.argmax(dmat), dmat.shape)
            s.update(
                center_pairwise_max=round(float(dmat.max()), 2),
                center_pairwise_mean=round(float(dmat[np.triu_indices(len(fits), 1)].mean()), 2),
                center_max_pair=f"{fits[int(i)]['file']} <-> {fits[int(j)]['file']}",
            )
    return s


def main() -> None:
    parser = argparse.ArgumentParser(description="circle_fit 接口离线回放测试")
    parser.add_argument("--model", type=Path, default=UNIFIED_MODEL.path)
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--no-draw", action="store_true")
    args = parser.parse_args()

    model = YOLO(str(args.model))
    for group in GROUPS:
        out_dir = OUT_ROOT / group["key"]
        out_dir.mkdir(parents=True, exist_ok=True)
        viz = None if args.no_draw else out_dir / "viz"
        if viz is not None:
            viz.mkdir(exist_ok=True)

        print(f"\n== {group['task']} (model {args.model}, class {group['key']}) ==")
        details = [run_one(model, group, f, args.conf, viz) for f in group["files"]]
        (out_dir / "metrics.jsonl").write_text(
            "\n".join(json.dumps(d, ensure_ascii=False) for d in details),
            encoding="utf-8")
        summary = summarize(group, details)
        (out_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    print(f"\n完成，结果目录: {OUT_ROOT}")


if __name__ == "__main__":
    main()
