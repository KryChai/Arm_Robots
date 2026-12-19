"""Uncalibrated pickup: pixel ring checks and a configurable fixed XY Jacobian."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from loader_app.core.exceptions import ConfigError, ServiceError


@dataclass
class PixelRing:
    center: np.ndarray
    holes: np.ndarray
    radius: float
    residual: float


def image_center(width, height):
    # Keep the same W/2, H/2 convention in control, export and downstream code.
    return np.array([width / 2.0, height / 2.0])


def pick_target_uv(width, height, session_data):
    result = session_data.get("auto_level_result")
    if session_data.get("auto_level_config") is not None:
        if not isinstance(result, dict) or result.get("status") != "ready":
            raise ConfigError("自动调平和 XY 辨识尚未完成")
        target = np.asarray(result.get("target_uv"), dtype=float)
        if target.shape != (2,) or not np.isfinite(target).all() or np.any(target < 0) or np.any(target >= [width, height]):
            raise ConfigError("磁吸补偿 UV 目标无效")
        return target
    return image_center(width, height)


def validate_pick_uv(policy):
    matrix = np.asarray(policy.initial_jacobian, dtype=float)
    if (matrix.shape != (2, 2) or not np.isfinite(matrix).all()
            or np.linalg.cond(matrix) > policy.condition_max):
        raise ConfigError("第一阶段 INITIAL_JACOBIAN 必须是有限、非奇异的 2×2 矩阵")
    for name in ("condition_max", "residual_max_px", "spacing_tolerance_deg",
                 "min_separation_px", "min_radius_px", "stability_px", "gain_error_scale"):
        value = getattr(policy, name)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ConfigError(f"第一阶段像素参数 {name} 必须是有限正数")
    near_limits = (policy.near_error_px, policy.near_step_mm)
    if near_limits != (None, None) and not all(
            value is not None and math.isfinite(value) and value > 0 for value in near_limits):
        raise ConfigError("第一阶段近端误差阈值和步长上限必须同时为有限正数")
    return matrix


def _circle_fit(pts):
    """代数最小二乘拟合像素圆，返回圆心与半径。"""
    mean = pts.mean(axis=0)
    centered = pts - mean
    design = np.column_stack([2 * centered, np.ones(len(pts))])
    coefficients, _, rank, _ = np.linalg.lstsq(design, np.sum(centered**2, axis=1), rcond=None)
    if rank < 3:
        raise ServiceError("孔位退化，不能拟合像素圆环")
    center = mean + coefficients[:2]
    radius_squared = float(coefficients[:2] @ coefficients[:2] + coefficients[2])
    if radius_squared <= 0 or not math.isfinite(radius_squared):
        raise ServiceError("像素圆环半径无效")
    return center, math.sqrt(radius_squared)


def select_ring_points(pts, count, policy):
    """从多余候选点中挑出等角分布且共圆的 count 个孔位。

    圆环上可能存在与孔位同圆的螺钉等干扰特征，后端只按置信度过滤时无法
    与真实孔位区分。这里以每个候选点为起点，按 360/count 依次寻找最近的
    候选点，取角度误差与径向残差之和最小的一组；找不到时保持失败。
    """
    center, _ = _circle_fit(pts)
    angles = np.mod(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0]), 2 * math.pi)
    step = 2 * math.pi / count
    tolerance = math.radians(policy.spacing_tolerance_deg)
    best = None
    for anchor in range(len(pts)):
        chosen = [anchor]
        angular = [0.0]
        for index in range(1, count):
            target = angles[anchor] + index * step
            deltas = np.abs(np.mod(angles - target + math.pi, 2 * math.pi) - math.pi)
            deltas[chosen] = np.inf
            nearest = int(np.argmin(deltas))
            if deltas[nearest] > tolerance:
                chosen = None
                break
            chosen.append(nearest)
            angular.append(float(deltas[nearest]))
        if chosen is None:
            continue
        subset = pts[chosen]
        try:
            subset_center, subset_radius = _circle_fit(subset)
        except ServiceError:
            continue
        radial = np.abs(np.linalg.norm(subset - subset_center, axis=1) - subset_radius)
        if float(radial.max()) > policy.residual_max_px:
            continue
        score = max(angular) + float(radial.max())
        if best is None or score < best[0]:
            best = (score, subset)
    if best is None:
        raise ServiceError(
            f"圆环在 {len(pts)} 个候选点中找不到 {count} 个均匀分布的共圆孔位"
        )
    return best[1]


def fit_pixel_ring(points, count, width, height, policy, min_count=None):
    """Fit the ring locally; never substitute the backend's centre.

    count 是圆环的标准孔数，min_count 是允许参与拟合的最少孔数。检出少于标准
    孔数但达到 min_count 时，用现有孔位拟合整圆并跳过等角分布校验（环不完整）。
    """
    pts = np.asarray(points, dtype=float)
    if count < 3 or pts.ndim != 2 or pts.shape[1] != 2 or not np.isfinite(pts).all():
        raise ServiceError(f"圆环必须包含 {count} 个有效孔位，实际形状 {pts.shape}")
    minimum = count if min_count is None else min(int(min_count), count)
    if minimum < 3:
        raise ServiceError("圆拟合至少需要 3 个孔位")
    if len(pts) > count:
        pts = select_ring_points(pts, count, policy)
    if len(pts) < minimum:
        raise ServiceError(f"圆环至少需要 {minimum} 个有效孔位，实际形状 {pts.shape}")
    if (np.any(pts < 0) or np.any(pts[:, 0] >= width)
            or np.any(pts[:, 1] >= height)):
        raise ServiceError("圆环孔位超出图像范围")
    distances = np.linalg.norm(pts[:, None] - pts[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    if np.min(distances) < policy.min_separation_px:
        raise ServiceError("圆环存在重复或距离过近的孔位")
    center, radius = _circle_fit(pts)
    if radius < policy.min_radius_px or not (0 <= center[0] < width and 0 <= center[1] < height):
        raise ServiceError("像素圆环过小或圆心超出图像范围")
    residual = float(np.max(np.abs(np.linalg.norm(pts - center, axis=1) - radius)))
    if residual > policy.residual_max_px:
        raise ServiceError(f"像素圆环拟合残差过大: {residual:.3f} px")
    angles = np.mod(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0]), 2 * math.pi)
    order = np.argsort(angles)
    if len(pts) == count:
        gaps = np.diff(np.r_[angles[order], angles[order][0] + 2 * math.pi])
        if np.max(np.abs(np.degrees(gaps) - 360.0 / count)) > policy.spacing_tolerance_deg:
            raise ServiceError("孔位不符合完整圆环的均匀角度分布")
    return PixelRing(center, pts[order], radius, residual)


def pick_control_step(error, jacobian, policy, tuning, *, diagnostics=None):
    matrix = np.asarray(jacobian, dtype=float) / policy.position_px
    error = np.asarray(error, dtype=float)
    normalized = error / policy.position_px
    error_px = float(np.linalg.norm(error))
    norm = error_px / policy.position_px
    gain = policy.gain_min + (policy.gain_max - policy.gain_min) * norm / (norm + tuning.gain_error_scale)
    delta = -gain * np.linalg.solve(matrix.T @ matrix + policy.damping * np.eye(2),
                                    matrix.T @ normalized)
    length = float(np.linalg.norm(delta))
    if not np.isfinite(delta).all():
        raise ServiceError("第一阶段 XY 修正无效")
    step_limit_mm = policy.max_step_mm
    if tuning.near_error_px is not None and error_px <= tuning.near_error_px:
        step_limit_mm = min(step_limit_mm, tuning.near_step_mm)
    if length > step_limit_mm:
        delta *= step_limit_mm / length
    if diagnostics is not None:
        diagnostics.update(effective_gain=float(gain),requested_step_mm=length,
                           step_limit_mm=step_limit_mm, step_limited=length>step_limit_mm)
    return delta


def validate_pick_reference(payload, piece, session_data, mode):
    """Reject stale, cross-session, cross-mode or inconsistent pixel artifacts."""
    if payload.get("schema_version") != 2 or payload.get("stage") != "phase1_pick_uv":
        raise ConfigError("需要免标定第一阶段生成的版本 2 UV 参考，请重新取件")
    if (payload.get("coordinate_frame") != "image_uv" or payload.get("coordinate_unit") != "pixel"
            or payload.get("pixel_origin") != "top_left"
            or payload.get("ring_center_source") != "client_pixel_ring_fit"):
        raise ConfigError("UV 参考坐标约定或像素圆拟合来源不正确")
    if payload.get("capture_mode") != mode:
        raise ConfigError("UV 参考模式不匹配；真机第一阶段圆心必须来自真机采集")
    if payload.get("session_id") != session_data["session_id"] or payload.get("piece_name") != piece.name:
        raise ConfigError("第一阶段 UV 参考不属于当前会话或工件")
    if session_data.get("auto_level_config") is not None:
        signature = session_data.get("auto_level_result", {}).get("signature")
        if payload.get("image_geometry") != "rectified" or not signature or payload.get("auto_level_signature") != signature:
            raise ConfigError("UV 参考与调平图像几何/配置签名不一致")
    hole_count = payload.get("hole_count")
    if (not isinstance(hole_count, int)
            or not piece.min_required_holes <= hole_count <= piece.expected_holes):
        raise ConfigError("第一阶段 UV 参考孔数不匹配")
    size = payload.get("image_size", {})
    width, height = piece.place_calibration.image_width, piece.place_calibration.image_height
    if size != {"width": width, "height": height}:
        raise ConfigError("第一阶段 UV 参考分辨率与第二阶段不一致")
    try:
        ring = fit_pixel_ring(payload.get("holes_uv"), piece.expected_holes, width, height,
                              piece.pick_uv, piece.min_required_holes)
        center = np.asarray(payload.get("ring_center_uv"), dtype=float)
        if (center.shape != (2,) or not np.isfinite(center).all()
                or not np.allclose(center, ring.center, atol=1e-4, rtol=0)
                or not math.isclose(float(payload.get("radius_px", math.nan)), ring.radius, rel_tol=1e-6)):
            raise ValueError("圆心或像素半径与保存孔位不一致")
        if np.linalg.norm(center - pick_target_uv(width, height, session_data)) > piece.pickup.position_px:
            raise ValueError("保存圆心未满足第一阶段对中阈值")
    except (ServiceError, TypeError, ValueError) as error:
        raise ConfigError(f"第一阶段 UV 参考无效: {error}") from error
