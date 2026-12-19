"""Resolve immutable, session-bound camera/tool/servo configuration before enabling hardware."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from loader_app.core.exceptions import ConfigError
from parameters import auto_cam_level as P
from .control import ControlSettings
from .features_geometry import CameraModel, finite
from .focus_learning import FocusSettings
from .pose_features import PoseFeatures
from .shape_features import ShapeFeatures
from .xy_learning import XYLearningSettings


def cli_options(args):
    if getattr(args, "level_config", None) and not args.auto_level:
        raise ConfigError("--level-config 需要 --auto-level")
    focus_learning = getattr(args, "focus_learning", False)
    if focus_learning and not getattr(args, "auto_level", False):
        raise ConfigError("--focus-learning 需要 --auto-level")
    if not getattr(args, "auto_level", False):
        return None
    path = getattr(args, "level_config", None)
    options = json.loads(Path(path).read_text(encoding="utf-8-sig")) if path else {}
    if not isinstance(options, dict):
        raise ConfigError("调平配置必须是 JSON 对象")
    if focus_learning and options.get("focus_learning") is None:
        options["focus_learning"] = {}
    return options


def resolve_auto_level_options(args):
    """CLI 的 --auto-level 优先；未显式指定时读取位置预设里的可选 AUTO_LEVEL 配置。"""
    options = cli_options(args)
    if options is not None:
        return options
    preset_name = getattr(args, "position_preset", None)
    if not preset_name:
        return None
    from parameters.position_presets import get_position_preset
    spec = getattr(get_position_preset(preset_name), "AUTO_LEVEL", None)
    if not spec:
        return None
    if isinstance(spec, dict):
        return dict(spec)
    path = Path(spec).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    options = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(options, dict):
        raise ConfigError("位置预设的 AUTO_LEVEL 配置必须是 JSON 对象")
    return options


def add_arguments(parser):
    parser.add_argument("--auto-level", action="store_true", help="观察位自动调平，再重新辨识 XY")
    parser.add_argument("--level-config", type=Path, help="实测相机、工具和调平参数 JSON")
    parser.add_argument("--focus-learning", action="store_true", help="在调平和雅可比探测前学习并保存对焦档位")


class LevelConfig:
    def __init__(self, raw, piece, virtual, *, legacy_xy=False):
        if not isinstance(raw, dict):
            raise ConfigError("调平配置必须是 JSON 对象")
        cal = piece.pick_calibration
        default_rotation = np.asarray(cal.tcp_from_camera).reshape(4, 4)[:3, :3].tolist() if virtual else []
        defaults = dict(source="simulation" if virtual else "unconfigured", camera_id="synthetic" if virtual else "",
            camera_matrix=np.asarray(cal.intrinsics).reshape(3, 3).tolist() if virtual else [],
            distortion=(cal.distortion or [0.] * 5) if virtual else [0.] * 5, image_size=[cal.image_width, cal.image_height],
            camera_rotation_in_tcp=default_rotation, expected_tcp_offset=[] if not virtual else [0.] * 6,
            ring_radius_mm=piece.radius_mm if virtual else None,
            ellipse_endpoint="/api/usb_hole_ellipse_refine", scheme="pose", control={},
            base_ellipse_endpoint=None, base_ring_radius_mm=None,
            tolerance=None, xy_probe_mm=P.XY_PROBE_MM, samples=P.MEASUREMENT_SAMPLES,
            settle_s=P.SETTLE_S, pickup_observe_z_mm=None,
            camera_to_magnet_offset_tcp_mm=[0.] * 3 if virtual else [],
            tool_approach_axis_tcp=np.asarray(default_rotation)[:, 2].tolist() if virtual else [],
            virtual_initial_tilt_deg=P.VIRTUAL_INITIAL_TILT_DEG if virtual else [0., 0.])
        if not legacy_xy:
            defaults['xy_learning'] = dict(P.XY_LEARNING)
        unknown = set(raw) - set(defaults) - {"focus_learning"}
        if unknown:
            raise ConfigError(f"未知调平参数: {sorted(unknown)}")
        self.data = defaults | raw
        d = self.data
        try:
            focus = d.pop("focus_learning", None)
            self.focus_learning = None if focus is None else FocusSettings(**focus)
            if self.focus_learning is not None:
                d["focus_learning"] = {key: value for key, value in asdict(self.focus_learning).items()
                                       if value is not None}
            if d["source"] != ("simulation" if virtual else "hardware") or not str(d["camera_id"]).strip():
                raise ValueError("真机必须提供 source=hardware、camera_id 和实测相机/工具参数")
            if not virtual:
                required = {"camera_matrix", "distortion", "image_size", "camera_rotation_in_tcp",
                            "expected_tcp_offset", "ring_radius_mm", "camera_to_magnet_offset_tcp_mm",
                            "tool_approach_axis_tcp"}
                if required-set(raw):
                    raise ValueError(f"真机必须显式填写实测参数: {sorted(required-set(raw))}")
            if not virtual and not np.allclose(finite(d["virtual_initial_tilt_deg"], (2,)), 0):
                raise ValueError("仿真扰动禁止用于真机")
            self.camera = CameraModel(d["camera_matrix"], d["distortion"], d["image_size"])
            if self.camera.image_size != (cal.image_width, cal.image_height):
                raise ValueError("调平分辨率与取件配置不一致")
            if self.camera.image_size != (piece.place_calibration.image_width, piece.place_calibration.image_height):
                raise ValueError("取放必须使用相同原图分辨率")
            if self.focus_learning is not None:
                self.focus_learning.validate(self.camera.image_size)
            self.camera_rotation = finite(d["camera_rotation_in_tcp"], (3, 3))
            if (not np.allclose(self.camera_rotation.T @ self.camera_rotation, np.eye(3), atol=1e-6)
                    or not np.isclose(np.linalg.det(self.camera_rotation), 1., atol=1e-6)):
                raise ValueError("相机到 TCP 的旋转无效")
            finite(d["expected_tcp_offset"], (6,))
            self.offset = finite(d["camera_to_magnet_offset_tcp_mm"], (3,))
            tool_axis = finite(d["tool_approach_axis_tcp"], (3,))
            if (not np.isclose(np.linalg.norm(tool_axis), 1., atol=1e-6)
                    or tool_axis @ self.camera_rotation[:, 2] < np.cos(np.deg2rad(.5))):
                raise ValueError("磁吸接近方向必须与相机光轴同向平行（安装误差不超过 0.5°）")
            if abs(self.offset @ self.camera_rotation[:, 2]) > .1:
                raise ValueError("相机到磁铁的对中补偿必须位于成像平面内")
            for name in ("ring_radius_mm", "xy_probe_mm"):
                if isinstance(d[name], bool) or not np.isfinite(d[name]) or d[name] <= 0:
                    raise ValueError(f"{name} 必须为实测正数")
            if d["xy_probe_mm"] > piece.pickup.max_step_mm:
                raise ValueError("XY 探测步长超过取件单步上限")
            if type(d["samples"]) is not int or d["samples"] < 3:
                raise ValueError("每次观测至少采集三张新照片")
            if not np.isfinite(d["settle_s"]) or d["settle_s"] < 0:
                raise ValueError("settle_s 必须为有限非负数")
            if d["pickup_observe_z_mm"] is not None and not np.isfinite(d["pickup_observe_z_mm"]):
                raise ValueError("最终取件观察高度无效")
            if d["pickup_observe_z_mm"] is not None:
                from loader_app.profile import waypoint_pose
                if (piece.pick_contact_z_mm is None or not piece.pick_path
                        or not piece.pick_contact_z_mm < d["pickup_observe_z_mm"] <= waypoint_pose(piece.pick_path[-1])[2]):
                    raise ValueError("最终取件观察高度必须位于接触 Z 与示教观察 Z 之间")
            if d["scheme"] not in ("pose", "shape"):
                raise ValueError("scheme 必须为 pose 或 shape")
            from .ellipse_client import ellipse_refinement_url
            ellipse_refinement_url("http://service" + d["ellipse_endpoint"])
            if d["base_ellipse_endpoint"] is not None:
                ellipse_refinement_url("http://service" + d["base_ellipse_endpoint"])
            if d["base_ring_radius_mm"] is not None and (
                    not np.isfinite(d["base_ring_radius_mm"]) or d["base_ring_radius_mm"] <= 0):
                raise ValueError("底座孔圈半径必须为实测正数")
            finite(d["virtual_initial_tilt_deg"], (2,))
            self.control = ControlSettings(**d["control"]).validate()
            d["control"] = asdict(self.control)
            learning = dict(P.XY_LEARNING) | d.get('xy_learning',{'mode':'fixed'})
            self.xy_learning = XYLearningSettings(**learning).validate()
            if 'xy_learning' in d:
                d['xy_learning'] = asdict(self.xy_learning)
            self.pose_feature = PoseFeatures(self.camera, piece.expected_holes, d["ring_radius_mm"])
            self.feature = self.pose_feature if d["scheme"] == "pose" else ShapeFeatures(self.camera, piece.expected_holes)
            d["tolerance"] = d["tolerance"] or ([float(np.deg2rad(.5))] * 2 if d["scheme"] == "pose" else [.002, .002, .0008, .0008])
            self.tolerance = finite(d["tolerance"], (2 if d["scheme"] == "pose" else 4,))
            if np.any(self.tolerance <= 0):
                raise ValueError("调平特征容差必须为正数")
            encoded = json.dumps(dict(config=d, count=piece.expected_holes, perception=P.PERCEPTION_VERSION), sort_keys=True, allow_nan=False)
            self.signature = hashlib.sha256(encoded.encode()).hexdigest()
        except (TypeError, ValueError, KeyError) as exc:
            raise ConfigError(f"调平配置无效: {exc}") from exc
