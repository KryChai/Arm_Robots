"""现场装配配置；示教和标定没有真机默认值。"""
from __future__ import annotations
import json
import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import get_type_hints, get_origin, get_args
import numpy as np
from loader_app.core.exceptions import ConfigError
from loader_app.services.model_registry import get_model, ResultShape

@dataclass
class Waypoint:
    pose: list[float] = field(default_factory=list)
    joints: list[float] = field(default_factory=list)
    virtual_pose: list[float] = field(default_factory=list)
    speed: float = 20.0
    acc: float = 50.0

@dataclass
class CameraCalibration:
    intrinsics: list[float] = field(default_factory=list)
    distortion: list[float] = field(default_factory=list)
    expected_tcp_offset: list[float] = field(default_factory=list)
    tcp_from_camera: list[float] = field(default_factory=list)
    plane_z_mm: float = 0.0
    image_width: int = 800
    image_height: int = 600
    pose_convention_verified: bool = False

    @property
    def image_size(self) -> tuple[int, int]:
        return self.image_width, self.image_height

@dataclass
class ServoPolicy:
    position_px: float = 1.0
    angle_deg: float = 0.2
    stable_frames: int = 3
    max_iterations: int = 200
    detection_retries: int = 3
    gain_min: float = 0.08
    gain_max: float = 0.3
    damping: float = 0.01
    max_step_mm: float = 1.0
    max_step_deg: float = 1.0
    max_travel_mm: float = 50.0
    max_rotation_deg: float = 45.0
    settle_s: float = 0.1
    confidence: float = 0.5

@dataclass
class PickUVPolicy:
    initial_jacobian: list[list[float]] = field(default_factory=lambda: [[-2., 0.], [0., 2.]])
    condition_max: float = 1e6
    residual_max_px: float = 2.0
    spacing_tolerance_deg: float = 8.0
    min_separation_px: float = 3.0
    min_radius_px: float = 5.0
    stability_px: float = 0.5
    gain_error_scale: float = 15.0
    near_error_px: float | None = None
    near_step_mm: float | None = None

@dataclass
class WorkpieceProfile:
    name: str = ''
    pick_model: str = ''
    base_model: str = 'base_hole_circle_fit'
    expected_holes: int = 0
    min_holes: int = 0
    radius_mm: float = 0.0
    ring_tolerance_mm: float = 1.0
    pick_path: list[Waypoint] = field(default_factory=list)
    pick_contact_z_mm: float | None = 0.0
    transfer_path: list[Waypoint] = field(default_factory=list)
    place_contact_z_mm: float = 0.0
    loader_retreat_path: list[Waypoint] = field(default_factory=list)
    pick_calibration: CameraCalibration = field(default_factory=CameraCalibration)
    place_calibration: CameraCalibration = field(default_factory=CameraCalibration)
    pickup: ServoPolicy = field(default_factory=ServoPolicy)
    pick_uv: PickUVPolicy = field(default_factory=PickUVPolicy)
    alignment: ServoPolicy = field(default_factory=ServoPolicy)
    magnetic_do: int = 0
    magnetic_on: bool = True
    payload_loaded: int = -1
    payload_empty: int = -1
    place_descent_waypoint_xyz: list[float] | None = None

    @property
    def min_required_holes(self) -> int:
        """参与圆拟合的最少孔数；未配置时要求整环。"""
        return self.min_holes if self.min_holes > 0 else self.expected_holes

@dataclass
class PickPlaceConfig:
    version: int = 1
    calibrated: bool = False
    simulation: bool = False
    pieces: list[WorkpieceProfile] = field(default_factory=lambda: [WorkpieceProfile(name='回转工件'), WorkpieceProfile(name='托板工件')])

    @classmethod
    def load(cls, path: str | Path) -> 'PickPlaceConfig':
        try:
            data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
            result = decode(cls, data)
            if result.version != 1:
                raise ConfigError('不支持的装配配置版本')
            return result
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ConfigError(f'装配配置读取失败: {exc}') from exc

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding='utf-8')

    def piece(self, name: str) -> WorkpieceProfile:
        matches = [p for p in self.pieces if p.name == name]
        if len(matches) != 1:
            raise ConfigError(f'工件配置不存在或名称重复: {name}')
        return matches[0]

    def validate(self, real=False):
        if self.version != 1:
            raise ConfigError('不支持的取放配置版本')
        if not self.pieces or len({p.name for p in self.pieces}) != len(self.pieces):
            raise ConfigError('工件名称必须唯一且至少配置一个工件')
        if real and self.simulation:
            raise ConfigError('真机不能使用仿真配置')
        sizes = {c.image_size for p in self.pieces for c in (p.pick_calibration, p.place_calibration)}
        if real and len(sizes) != 1:
            raise ConfigError('USB 相机的取放图像分辨率必须一致')
        for p in self.pieces:
            if not p.name or p.expected_holes < 3:
                raise ConfigError('需明确圆环孔数，至少为3')
            if p.min_holes and not 3 <= p.min_holes <= p.expected_holes:
                raise ConfigError('最少孔数必须介于 3 与期望孔数之间')
            if not real:
                for attr in ('radius_mm', 'ring_tolerance_mm'):
                    positive(getattr(p, attr), attr)
            from loader_app.pick_uv import validate_pick_uv
            validate_pick_uv(p.pick_uv)
            for key in (p.pick_model, p.base_model):
                try:
                    m = get_model(key)
                except KeyError as exc:
                    raise ConfigError('请指定现场实际使用的模型') from exc
                if m.shape is not ResultShape.CIRCLE_FIT:
                    raise ConfigError('模型需要返回全部圆环孔位')
            validate_path(p.pick_path, allow_xyz_only=real)
            for path in (p.transfer_path, p.loader_retreat_path):
                validate_path(path)
            for cal in (p.pick_calibration, p.place_calibration):
                if min(cal.image_width,cal.image_height)<1:
                    raise ConfigError('图像分辨率无效')
                if not real:
                    validate_calibration(cal, False)
            for policy in (p.pickup, p.alignment):
                validate_policy(policy)
            if p.magnetic_do < 0 or p.payload_loaded < -1 or p.payload_empty < -1:
                raise ConfigError('磁吸 IO 或负载编号无效')
            for z in (p.pick_contact_z_mm, p.place_contact_z_mm):
                if z is None or not math.isfinite(z):
                    raise ConfigError('接触高度必须为有限数值')
            pick, place = (waypoint_pose(p.pick_path[-1]), waypoint_pose(p.transfer_path[-1]))
            if pick[2] <= p.pick_contact_z_mm or place[2] <= p.place_contact_z_mm:
                raise ConfigError('观测位姿必须高于接触位姿')
            from loader_app.geometry import planar_orientation_compatible
            from loader_app.core.types import Pose
            if len(pick) == 6 and not planar_orientation_compatible(
                    Pose.from_sequence(pick), Pose.from_sequence(place)):
                raise ConfigError('平面对齐要求取放姿态仅相差绕基坐标 Z 轴的旋转')

def decode(kind, value):
    if kind == (float | None):
        return None if value is None else decode(float, value)
    if kind == (list[float] | None):
        return None if value is None else decode(list[float], value)
    if is_dataclass(kind):
        if not isinstance(value, dict):
            raise TypeError('配置对象应为字典')
        hints = get_type_hints(kind)
        unknown = set(value) - {f.name for f in fields(kind)}
        if unknown:
            raise ConfigError(f'未知配置字段: {sorted(unknown)}')
        return kind(**{f.name: decode(hints[f.name], value[f.name]) for f in fields(kind) if f.name in value})
    if get_origin(kind) is list:
        if not isinstance(value, list):
            raise TypeError('配置列表类型错误')
        return [decode(get_args(kind)[0], v) for v in value]
    if kind is bool and (not isinstance(value, bool)):
        raise TypeError('布尔配置必须为 true/false')
    if kind is int and (not isinstance(value, int) or isinstance(value, bool)):
        raise TypeError('整数配置类型错误')
    if kind is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError('数值配置类型错误')
        return float(value)
    if kind is str and (not isinstance(value, str)):
        raise TypeError('文本配置类型错误')
    return value

def positive(value, label):
    if not math.isfinite(value) or value <= 0:
        raise ConfigError(f'{label} 必须是有限正数')

def vec(values, count, label):
    result = np.asarray(values, dtype=float)
    if result.shape != (count,) or not np.isfinite(result).all():
        raise ConfigError(f'{label} 应有 {count} 个有限数值')
    return result

def matrix(values, size, label, invertible=False):
    result = vec(values, size * size, label).reshape(size, size)
    if invertible and np.linalg.cond(result) > 100000000.0:
        raise ConfigError(f'{label} 不可逆或病态')
    return result

def waypoint_pose(w):
    return w.pose if w.pose else w.virtual_pose

def validate_path(path, *, allow_xyz_only=False):
    if not path:
        raise ConfigError('示教路径不能为空')
    for w in path:
        if bool(w.pose) == bool(w.joints):
            raise ConfigError('每个示教点必须填写 TCP 位姿或关节角，不能同时填写')
        if allow_xyz_only and len(w.pose) == 3:
            vec(w.pose, 3, '取料观察点 XYZ')
        else:
            vec(w.pose or w.joints, 6, '示教点')
        if w.joints:
            vec(w.virtual_pose, 6, '关节示教点的离线 TCP 位姿')
        positive(w.speed, '示教速度')
        positive(w.acc, '示教加速度')

def validate_calibration(cal, real):
    k = matrix(cal.intrinsics, 3, '相机内参', invertible=True)
    t = matrix(cal.tcp_from_camera, 4, '相机到 TCP 变换')
    r = t[:3, :3]
    if not np.allclose(t[3], [0, 0, 0, 1]) or not np.allclose(r.T @ r, np.eye(3), atol=1e-05) or (not np.isclose(np.linalg.det(r), 1, atol=1e-05)):
        raise ConfigError('相机到 TCP 变换不是有效刚体变换')
    if k[0, 0] <= 0 or k[1, 1] <= 0 or (not np.allclose(k[2], [0, 0, 1])):
        raise ConfigError('相机内参无效')
    if len(cal.distortion) not in (0, 4, 5, 8, 12, 14) or not np.isfinite(cal.distortion).all():
        raise ConfigError('畸变参数格式错误')
    if not math.isfinite(cal.plane_z_mm) or cal.image_width < 1 or cal.image_height < 1:
        raise ConfigError('工作面或图像尺寸无效')
    if real:
        vec(cal.expected_tcp_offset, 6, '标定时的实际 TCP 偏移')
    if real and (not cal.pose_convention_verified):
        raise ConfigError('请先确认 SDK 的位姿旋转约定与标定一致')

def validate_policy(p):
    for name in ('position_px', 'angle_deg', 'gain_min', 'gain_max', 'damping', 'max_step_mm', 'max_step_deg', 'max_travel_mm', 'max_rotation_deg'):
        positive(getattr(p, name), name)
    if not 0 < p.gain_min <= p.gain_max <= 1 or not 0 <= p.confidence <= 1:
        raise ConfigError('伺服增益或置信度范围无效')
    if p.stable_frames < 1 or p.max_iterations < p.stable_frames or p.detection_retries < 0:
        raise ConfigError('伺服迭代与稳定帧数配置无效')
    if not math.isfinite(p.settle_s) or p.settle_s < 0:
        raise ConfigError('稳定等待时间无效')
