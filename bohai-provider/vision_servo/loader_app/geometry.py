"""相机随臂运动的平面几何；所有长度使用 mm，图像使用 px。"""
from __future__ import annotations
import math
from dataclasses import dataclass
import cv2
import numpy as np
from loader_app.core.exceptions import ServiceError
from loader_app.core.types import Pose
from loader_app.profile import CameraCalibration, ServoPolicy


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def rotation(pose):
    """SDK 原生轴角旋转向量（度）对应的旋转矩阵。"""
    vector = np.radians([pose.rx, pose.ry, pose.rz])
    if not np.isfinite(vector).all():
        raise ServiceError("机器人姿态含无效轴角数值")
    return cv2.Rodrigues(vector)[0]


def rotation_distance_deg(actual, expected):
    relative = rotation(actual) @ rotation(expected).T
    return math.degrees(math.acos(float(np.clip((np.trace(relative)-1)/2, -1, 1))))


def planar_delta(pose, delta):
    """基坐标 XY 平移（mm）及绕基坐标 Z 旋转（deg），TCP 位置为旋转中心。"""
    values = np.asarray(delta, dtype=float)
    if values.shape not in ((2,), (3,)) or not np.isfinite(values).all():
        raise ServiceError("平面运动增量无效")
    target = Pose(pose.x+float(values[0]), pose.y+float(values[1]), pose.z,
                  pose.rx, pose.ry, pose.rz)
    if len(values) == 3 and values[2] != 0:
        rz = cv2.Rodrigues(np.array([0., 0., math.radians(float(values[2]))]))[0]
        vector = np.degrees(cv2.Rodrigues(rz @ rotation(pose))[0].ravel())
        target.rx, target.ry, target.rz = map(float, vector)
    return target


def planar_orientation_compatible(first, second, tolerance_deg=0.1):
    """取放姿态只允许相差绕世界 Z 的旋转，不比较轴角分量。"""
    relative = rotation(second) @ rotation(first).T
    return math.degrees(math.acos(float(np.clip(relative[2, 2], -1, 1)))) <= tolerance_deg


def transform(pose):
    t = np.eye(4)
    t[:3, :3] = rotation(pose)
    t[:3, 3] = [pose.x, pose.y, pose.z]
    return t


def apply(t, points):
    a = np.asarray(points, dtype=float).reshape(-1, 3)
    return a @ t[:3, :3].T + t[:3, 3]


class PlaneCamera:
    def __init__(self, calibration: CameraCalibration):
        self.cal = calibration
        self.k = np.array(calibration.intrinsics, dtype=float).reshape(3, 3)
        self.tcp_camera = np.array(calibration.tcp_from_camera, dtype=float).reshape(4, 4)
        self.dist = np.array(calibration.distortion or [0]*5, dtype=float)

    def camera_pose(self, pose):
        return transform(pose) @ self.tcp_camera

    def to_world(self, pixels, pose):
        pts = np.asarray(pixels, dtype=float).reshape(-1, 1, 2)
        if len(pts) == 0 or not np.isfinite(pts).all():
            raise ServiceError("没有有效孔位可映射到工作平面")
        rays = cv2.undistortPoints(pts, self.k, self.dist).reshape(-1, 2)
        directions = np.column_stack([rays, np.ones(len(rays))])
        t = self.camera_pose(pose)
        directions = directions @ t[:3, :3].T
        if np.any(np.abs(directions[:, 2]) < 1e-8):
            raise ServiceError("视线与装配工作面平行")
        distance = (self.cal.plane_z_mm-t[2, 3])/directions[:, 2]
        if np.any(distance <= 0) or not np.isfinite(distance).all():
            raise ServiceError("工作面位于相机后方，请检查标定")
        return t[:3, 3] + distance[:, None]*directions

    def project(self, world, pose):
        camera = apply(np.linalg.inv(self.camera_pose(pose)), world)
        if np.any(camera[:, 2] <= 1e-8):
            raise ServiceError("投影点在相机后方")
        pts, _ = cv2.projectPoints(camera, np.zeros(3), np.zeros(3), self.k, self.dist)
        return pts.reshape(-1, 2)


@dataclass
class Ring:
    center: np.ndarray
    holes: np.ndarray
    radius: float
    residual: float


def fit_ring(points, count, radius, tolerance):
    pts = np.asarray(points, dtype=float)
    if pts.shape != (count, 3) or count < 3 or not np.isfinite(pts).all():
        raise ServiceError(f"装配圆环需要 {count} 个有效孔，当前数量或坐标无效")
    # Centering avoids normal-equation instability at large base coordinates.
    mean = pts[:, :2].mean(axis=0)
    xy = pts[:, :2]-mean
    h = np.column_stack([2*xy, np.ones(count)])
    coeff, _, rank, _ = np.linalg.lstsq(h, np.sum(xy*xy, axis=1), rcond=None)
    if rank < 3:
        raise ServiceError("孔位共线，不能拟合装配圆环")
    center = np.r_[mean+coeff[:2], np.mean(pts[:, 2])]
    squared = np.dot(coeff[:2], coeff[:2])+coeff[2]
    if squared <= 0:
        raise ServiceError("装配圆环半径无效")
    fitted = math.sqrt(squared)
    residual = float(np.max(np.abs(np.linalg.norm(pts[:, :2]-center[:2], axis=1)-fitted)))
    if residual > tolerance or abs(fitted-radius) > tolerance:
        raise ServiceError("检测孔位不符合配置的装配圆环半径或拟合容差")
    order = np.argsort(np.arctan2(pts[:, 1]-center[1], pts[:, 0]-center[0]))
    return Ring(center, pts[order], fitted, residual)












def four_point_error(points):
    pts = np.asarray(points, dtype=float)
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        raise ServiceError("四点坐标无效")
    a, b, c, d = pts
    u, v = b-a, d-c
    if min(np.linalg.norm(u), np.linalg.norm(v)) < 1e-8:
        raise ServiceError("四点方向参考退化")
    return np.array([a[0]-c[0], a[1]-c[1],
                     wrap(math.atan2(u[1], u[0])-math.atan2(v[1], v[0]))])


def control_step(error, jacobian, policy: ServoPolicy, angular=False, gain_error_scale=15.0):
    scales = np.array([policy.position_px]*2 + ([math.radians(policy.angle_deg)] if angular else []))
    error = np.asarray(error)
    j = np.asarray(jacobian)/scales[:, None]
    e = error/scales
    if not np.isfinite(j).all() or not np.isfinite(e).all() or np.linalg.matrix_rank(j) < len(e):
        raise ServiceError("伺服响应矩阵退化或无效")
    gain = policy.gain_min+(policy.gain_max-policy.gain_min)*np.linalg.norm(e)/(np.linalg.norm(e)+gain_error_scale)
    delta = -gain*np.linalg.solve(j.T@j+policy.damping*np.eye(j.shape[1]), j.T@e)
    length = np.linalg.norm(delta[:2])
    if length > policy.max_step_mm:
        delta[:2] *= policy.max_step_mm/length
    if angular:
        delta[2] = np.clip(delta[2], -policy.max_step_deg, policy.max_step_deg)
    return delta


def numerical_jacobian(error_fn, angular=False, diff_mm=0.05):
    steps = [diff_mm]*2+([diff_mm] if angular else [])
    zero = np.zeros(len(steps))
    e = error_fn(zero)
    columns = []
    for axis, step in enumerate(steps):
        delta = zero.copy()
        delta[axis] = step
        # Central differences avoid one-sided bias and wrap the angular difference.
        de = error_fn(delta)-error_fn(-delta)
        if angular:
            de[2] = wrap(de[2])
        columns.append(de/(2*step))
    return np.column_stack(columns), e
