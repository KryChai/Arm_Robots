"""检测结果解析与业务计算逻辑。

将 YOLO 推理结果转换为接口需要的数据结构，包含螺孔中心提取、
最小二乘拟合圆以及通用目标解析。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.core.timing import stage

CIRCLE_FIT_MIN_POINTS = 3
CIRCLE_FIT_RESIDUAL_MAX_RADIUS_RATIO = 0.10


def circle_fit_quality(points):
    """Centered least squares, finite/rank checks, normalized residual quality."""
    quality = {"valid": False, "point_count": len(points), "reason": ""}
    if len(points) < CIRCLE_FIT_MIN_POINTS:
        quality["reason"] = "fewer_than_three_points"
        return (None, None, None), quality
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape != (len(points), 2) or not np.isfinite(pts).all():
        quality["reason"] = "invalid_coordinates"
        return (None, None, None), quality
    mean = pts.mean(axis=0)
    xy = pts-mean
    scale = float(np.max(np.linalg.norm(xy, axis=1)))
    if scale < 1e-9:
        quality["reason"] = "degenerate_points"
        return (None, None, None), quality
    xy /= scale
    h = np.column_stack([2*xy, np.ones(len(pts))])
    coeff, _, rank, singular = np.linalg.lstsq(h, np.sum(xy*xy, axis=1), rcond=None)
    if rank < 3 or singular[-1] / singular[0] < 1e-8:
        quality["reason"] = "collinear_or_ill_conditioned"
        return (None, None, None), quality
    squared_radius = float(np.dot(coeff[:2], coeff[:2])+coeff[2])
    if squared_radius <= 0 or not np.isfinite(squared_radius):
        quality["reason"] = "invalid_radius"
        return (None, None, None), quality
    center = mean+scale*coeff[:2]
    radius = scale*np.sqrt(squared_radius)
    residual = np.linalg.norm(pts-center, axis=1)-radius
    quality.update(residual_rms_px=float(np.sqrt(np.mean(residual**2))),
                   residual_max_px=float(np.max(np.abs(residual))))
    if quality["residual_max_px"] > CIRCLE_FIT_RESIDUAL_MAX_RADIUS_RATIO*radius:
        quality["reason"] = "excessive_residual"
        return (None, None, None), quality
    quality.update(valid=True, reason="")
    return (float(center[0]), float(center[1]), float(radius)), quality


def fit_circle(points: List[List[float]]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Backward-compatible circle API; corrected radius constant sign."""
    return circle_fit_quality(points)[0]


def class_ids_by_name(names) -> dict[str, int]:
    items = names.items() if isinstance(names, dict) else enumerate(names)
    return {str(name).strip().lower(): int(idx) for idx, name in items}


def parse_holes(
    result: Any, conf: float, class_id: int = 0, *, class_name: str | None = None,
) -> Tuple[List[Dict[str, float]], List[List[float]]]:
    """解析指定类别、置信度达标的螺孔中心，返回 (holes, point_set)。"""
    holes: List[Dict[str, float]] = []
    point_set: List[List[float]] = []

    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return holes, point_set

    if class_name is not None:
        class_id = class_ids_by_name(result.names)[class_name]

    for box in boxes:
        cls_id = int(box.cls.cpu().item())
        box_conf = float(box.conf.cpu().item())
        if cls_id != class_id or box_conf < conf:
            continue

        x1, y1, x2, y2 = box.xyxy.cpu().numpy()[0]
        center_x = float((x1 + x2) / 2)
        center_y = float((y1 + y2) / 2)
        holes.append({"conf": box_conf, "center_x": center_x, "center_y": center_y,
                      "x1": float(x1), "y1": float(y1),
                      "x2": float(x2), "y2": float(y2)})
        point_set.append([center_x, center_y])

    return holes, point_set


def parse_detections(
    result: Any, *, include_boxes: bool = False,
    class_name: str | None = None, conf: float = 0.0,
) -> List[Dict[str, Any]]:
    """解析检测目标，可按业务类别名和置信度过滤。"""
    detections: List[Dict[str, Any]] = []
    class_names = result.names if isinstance(result.names, dict) else dict(enumerate(result.names))

    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return detections

    selected_id = class_ids_by_name(class_names)[class_name] if class_name is not None else None
    for box in boxes:
        cls_id = int(box.cls.cpu().item())
        box_conf = float(box.conf.cpu().item())
        if (selected_id is not None and cls_id != selected_id) or box_conf < conf:
            continue
        x1, y1, x2, y2 = box.xyxy.cpu().numpy()[0]
        detection = {
            "class_id": cls_id,
            "class_name": class_names.get(cls_id, str(cls_id)),
            "confidence": box_conf if include_boxes else round(box_conf, 3),
            "center_x": float((x1 + x2) / 2),
            "center_y": float((y1 + y2) / 2),
        }
        if include_boxes:
            detection.update(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2))
        detections.append(detection)

    return detections


def build_best_hole_data(
    result: Any, conf: float, *,
    class_name: str | None = None,
    fallback_names: tuple[str, ...] = (),
) -> Dict[str, Any]:
    """构造「置信度最高单孔」接口返回数据。

    先按主类别解析；主类别没有达标结果时，才依次尝试 ``fallback_names``
    （例如桌上工件的 ``hole7_on_table``），避免与主类别目标混选。
    模型缺少某个别名类别时直接跳过，兼容旧权重。
    """
    if result is None:
        return {"msg": "模型未返回检测结果", "max_conf_hole": None}

    by_name = class_ids_by_name(result.names)
    holes: List[Dict[str, Any]] = []
    for name in ((class_name,) + fallback_names if class_name else (None,)):
        if name is None:
            batch, _ = parse_holes(result, conf)
        elif name in by_name:
            batch, _ = parse_holes(result, conf, class_id=by_name[name])
        else:
            continue
        if batch:
            for hole in batch:
                hole["class_name"] = name or ""
            holes = batch
            break

    if not holes:
        return {"msg": "未检测到符合置信度的孔", "max_conf_hole": None}

    holes.sort(key=lambda item: item["conf"], reverse=True)
    return {"msg": "成功获取置信度最高孔洞坐标", "max_conf_hole": holes[0]}


def build_circle_fit_data(
    result: Any, conf: float, noun: str = "螺孔", *, class_id: int = 0,
) -> Dict[str, Any]:
    """构造整圈拟合参数及质量；所有坐标/残差均基于原图像素。"""
    with stage("detect_parse"):
        holes, point_set = parse_holes(result, conf, class_id=class_id) if result is not None else ([], [])
    with stage("circle_fit"):
        (cx, cy, radius), quality = circle_fit_quality(point_set)
    if result is None:
        quality["reason"] = "no_result"
    fit_result = None
    if cx is not None:
        fit_result = {
            "circle_center_x": cx, "circle_center_y": cy, "radius": radius,
            "diameter": 2 * radius,
            "equation": {"h": cx, "k": cy, "r_squared": radius**2,
                         "D": -2 * cx, "E": -2 * cy,
                         "F": cx**2 + cy**2 - radius**2},
        }

    return {
        "msg": "模型未返回检测结果" if result is None else f"共检测到 {len(holes)} 个符合阈值{noun}",
        "algorithm": "normalized_algebraic_least_squares",
        "coordinate_frame": "original_image_pixels",
        "fit_parameters": {
            "class_id": class_id,
            "min_points": CIRCLE_FIT_MIN_POINTS,
            "residual_max_radius_ratio": CIRCLE_FIT_RESIDUAL_MAX_RADIUS_RATIO,
        },
        "all_holes": holes,
        "fit_circle": fit_result,
        "fit_quality": quality,
    }


def build_judge_data(
    result: Any, *, include_boxes: bool = False,
    class_name: str | None = None, conf: float = 0.0,
) -> Dict[str, Any]:
    """构造「拧紧/对准判断」接口返回数据。"""
    if result is None:
        return {"msg": "模型未返回检测结果", "detections": []}

    detections = parse_detections(result, include_boxes=include_boxes, class_name=class_name, conf=conf)
    return {"msg": f"共检测到 {len(detections)} 个目标", "detections": detections}
