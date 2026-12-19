"""Per-module configuration for focus, pixel-domain XY learning and geometric leveling."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .focus import FocusSettings
from .geometry import CameraModel, ImageFrame, finite, ring_points
from .level import ControlSettings
from .rotations import RotationSpace
from .xy import RLSXY, XYLearningSettings


def focus_value(value):
    if type(value) is not int or not 0 <= value <= 1023:
        raise ValueError("相机对焦档位必须是 0~1023 的整数")
    return value


@dataclass(frozen=True)
class XYCalibration:
    focus: int | None = None
    jacobian: object = None
    probe_mm: float | None = None
    noise_px: float = .5

    def validate(self, settings):
        if self.focus is not None:
            focus_value(self.focus)
        if self.jacobian is not None and self.probe_mm is not None:
            raise ValueError("XY 初始化的 jacobian 和 probe_mm 只能指定一项")
        if self.jacobian is not None:
            RLSXY(self.jacobian, settings)
        if self.probe_mm is not None and (
                type(self.probe_mm) not in (int, float) or not .2 <= self.probe_mm <= .6):
            raise ValueError("XY 物理探针范围为 0.2~0.6 mm")
        if type(self.noise_px) not in (int, float) or not 0 < self.noise_px <= 3:
            raise ValueError("XY 孔心重复测量噪声必须在 (0, 3] px")
        return self


@dataclass(frozen=True)
class ObservationConfig:
    fingerprint: str
    camera_id: str
    camera_index: int
    camera: CameraModel | ImageFrame
    ring_hole_count: int | None
    ring_radius_mm: float | None
    expected_high_tcp: object
    tcp_offset: object
    calibration_focus: int | None
    low_calibration_focus: int | None
    low_hole_roi_radius_px: int
    focus_settings: FocusSettings
    control: ControlSettings
    camera_rotation_in_tcp: object
    level_tolerance_deg: float
    pose_method: str
    cache_dir: Path
    focus_enabled: bool
    level_mode: str
    xy_settings: XYLearningSettings
    high_xy: XYCalibration | None
    low_xy: XYCalibration | None
    observation_only: bool
    focus_fingerprint: str | None = None
    level_focus: int | None = None

    @classmethod
    def load(cls, path=None, *, detection_url, image_size, focus_enabled, level_mode,
             xy_mode, observation_only, focus_path=None, xy_path=None, level_path=None):
        base = cls._read(path)
        focus = {**base, **cls._read(focus_path)} if focus_enabled else {}
        xy = {**base, **cls._read(xy_path)} if xy_mode != "fixed" else {}
        level = {**base, **cls._read(level_path)} if level_mode != "off" else {}
        data = {**base, **focus, **xy, **level}
        model = detection_url.rsplit("/", 1)[-1].removesuffix("_detect")
        for source in (base, focus, xy, level):
            if source.get("model", model) != model:
                raise ValueError(f"模块配置必须属于当前工件模型 {model}")
            if tuple(source.get("image_size", image_size)) != tuple(image_size):
                raise ValueError("模块分辨率与当前视觉伺服配置不同")
            for key in ("camera_id", "camera_index"):
                if key in source and source[key] != data[key]:
                    raise ValueError(f"模块配置的 {key} 不一致")
        camera_index = data.get("camera_index", 0)
        camera_id = data.get("camera_id", f"camera-{camera_index}")
        if (not isinstance(camera_id, str) or not camera_id.strip()
                or type(camera_index) is not int or camera_index < 0):
            raise ValueError("camera_id 和 camera_index 无效")
        camera = ImageFrame(image_size)
        count = radius = None
        level_focus = None
        taught = finite(data["expected_high_tcp"], (6,)) if data.get("expected_high_tcp") is not None else None
        offset = finite(data["tcp_offset"], (6,)) if data.get("tcp_offset") is not None else None
        if level_mode != "off":
            if level.get("calibration_verified") is not True or level.get("pose_convention") != "axis_angle_deg":
                raise ValueError("调平需要已实测的几何标定和 axis_angle_deg 位姿约定")
            camera = CameraModel(level["camera_matrix"], level["distortion"], image_size)
            level_focus = focus_value(level["calibration_focus"])
            count, radius = level["ring_hole_count"], level["ring_radius_mm"]
            ring_points(count, radius)
            if taught is None or offset is None:
                raise ValueError("调平需要 expected_high_tcp 和 tcp_offset")
        anchor = focus.get("high_focus", focus.get("calibration_focus", level_focus))
        if anchor is not None:
            anchor = focus_value(anchor)
        low_anchor = focus.get("low_focus", focus.get("low_calibration_focus"))
        if low_anchor is not None:
            low_anchor = focus_value(low_anchor)
        low_radius = focus.get("low_hole_roi_radius_px", 24)
        if type(low_radius) is not int or not 4 <= low_radius <= 256:
            raise ValueError("low_hole_roi_radius_px 必须是 4~256 的整数")
        settings = FocusSettings(**focus.get("focus", {})).validate(image_size)
        rotation = level.get("camera_rotation_in_tcp")
        if rotation is not None and taught is not None:
            RotationSpace(taught, rotation)
        if level_mode == "active" and (rotation is None or not observation_only):
            raise ValueError("主动调平需要实测 camera_rotation_in_tcp 和 --observation-only")
        control = ControlSettings(**level.get("level_control", {})).validate()
        tolerance = level.get("level_tolerance_deg", .5)
        method = level.get("pose_method", "pnp")
        if type(tolerance) not in (int, float) or not .05 <= tolerance <= 3 or method not in ("pnp", "homography"):
            raise ValueError("调平角度容差或平面位姿算法无效")
        xy_settings = XYLearningSettings(mode=xy_mode, **xy.get("xy_learning", {})).validate()
        default_xy = {"probe_mm": .3} if xy_mode == "online" else {}
        if xy_mode != "fixed" and not any(key in xy for key in ("high_xy", "low_xy")):
            xy = {**xy, "high_xy": default_xy, "low_xy": default_xy}
        high = cls._xy(xy.get("high_xy"), xy_settings)
        low = cls._xy(xy.get("low_xy"), xy_settings)
        if observation_only and xy_mode != "fixed":
            raise ValueError("观察诊断只运行高位焦距和调平，不运行装配 XY")
        if xy_mode == "shadow" and any(stage.probe_mm is not None for stage in (high, low) if stage):
            raise ValueError("影子模式不执行探针，请提供初始 jacobian 或省略 probe_mm")
        fingerprint = hashlib.sha256(json.dumps(
            [detection_url, data], sort_keys=True, allow_nan=False).encode()).hexdigest()[:20]
        focus_key = fingerprint
        if path is None or any(item is not None for item in (focus_path, xy_path, level_path)):
            focus_identity = {key: focus[key] for key in ("focus", "high_focus", "low_focus", "calibration_focus",
                              "low_calibration_focus", "low_hole_roi_radius_px") if key in focus}
            focus_key = hashlib.sha256(json.dumps([detection_url, camera_id, image_size, focus_identity],
                                                  sort_keys=True).encode()).hexdigest()[:20]
        return cls(fingerprint, camera_id, camera_index, camera, count, radius, taught,
                   offset, anchor, low_anchor, low_radius, settings, control, rotation, tolerance, method,
                   Path(focus.get("cache_dir", data.get("cache_dir", "runs/observation_learning"))), focus_enabled,
                   level_mode, xy_settings, high, low, observation_only, focus_key, level_focus)

    @staticmethod
    def _read(path):
        if path is None:
            return {}
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("模块配置必须为 JSON 对象")
        return data

    @staticmethod
    def _xy(data, settings):
        if data is None:
            return None
        if settings.mode == "online" and data.get("jacobian") is None and data.get("probe_mm") is None:
            data = {**data, "probe_mm": .3}
        return XYCalibration(**data).validate(settings)
