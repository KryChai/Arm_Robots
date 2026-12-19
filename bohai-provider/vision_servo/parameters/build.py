"""将宏变量生成可追溯的 JSON 输入快照；所有人工配置都在同目录参数文件。"""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

from parameters import common as c, phase1 as p, four_point, six_point, all_holes, simulation as sim
from parameters.position_presets import get_position_preset


def add_position_preset_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--test", dest="position_preset", action="store_const", const="test",
                       help="使用已保存的当前盖板工件位置参数测试")
    group.add_argument("--provider", dest="position_preset", action="store_const", const="provider",
                       help="使用实际工位上料参数测试（抓取同当前，放置参数待现场提供）")


def parse_points(value):
    import argparse
    if str(value).lower() == "all":
        return "all"
    if str(value) in ("4", "6"):
        return int(value)
    raise argparse.ArgumentTypeError("points 必须为 4、6 或 all")


def workspace():
    root = Path(__file__).resolve().parents[1]
    return (root / c.WORKSPACE_DIR).resolve()


def policy(module):
    return dict(
        position_px=module.POSITION_THRESH_PX, angle_deg=module.ANGLE_THRESH_DEG,
        stable_frames=module.STABLE_FRAMES, max_iterations=module.MAX_ITERATIONS,
        detection_retries=module.DETECTION_RETRIES, gain_min=module.GAIN_MIN,
        gain_max=module.GAIN_MAX, damping=module.DAMPING, max_step_mm=module.MAX_STEP_MM,
        max_step_deg=module.MAX_STEP_DEG, max_travel_mm=module.MAX_TRAVEL_MM,
        max_rotation_deg=module.MAX_ROTATION_DEG, settle_s=module.SETTLE_S,
        confidence=module.CONFIDENCE,
    )


def validate_tuning(module):
    validate_common()
    from loader_app.core.exceptions import ConfigError
    for name in ("PROBE_XY_MM", "PROBE_YAW_DEG", "PROBE_RETURN_SPEED", "PROBE_RETURN_ACC",
                 "JACOBIAN_CONDITION_MAX", "GAIN_ERROR_SCALE", "PLANAR_RESIDUAL_TOL_DEG",
                 "MIN_UPDATE_ACTION_NORM2"):
        value = getattr(module, name)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ConfigError(f"{module.__name__}.{name} 必须是有限正数")
    if not 0 < module.ASSOCIATION_SPACING_FRACTION <= 0.5:
        raise ConfigError("ASSOCIATION_SPACING_FRACTION 必须大于 0 且不超过 0.5")


def validate_common():
    from loader_app.core.exceptions import ConfigError
    for name in ("SERVO_SPEED", "SERVO_ACC", "Z_SPEED", "Z_ACC",
                 "Z_FAST_SPEED", "Z_FAST_ACC", "Z_APPROACH_MM",
                 "POSE_XYZ_TOL_MM", "POSE_ANGLE_TOL_DEG"):
        value = getattr(c, name)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ConfigError(f"{c.__name__}.{name} 必须是有限正数")
    if not isinstance(c.PATH_SETTLE_S, (int, float)) or not math.isfinite(c.PATH_SETTLE_S) \
            or c.PATH_SETTLE_S < 0:
        raise ConfigError("PATH_SETTLE_S 必须是有限非负数")


def profile(mode, points, *, pick_parameters=p, expected_holes=None, position_preset=None):
    if points not in (4, 6, "all") or mode not in ("real", "virtual"):
        raise ValueError("mode 必须为 real/virtual，points 必须为 4/6/all")
    m = {4: four_point, 6: six_point, "all": all_holes}[points]
    virtual = mode == "virtual"
    image_config = sim if virtual else c
    p = pick_parameters
    preset = get_position_preset(position_preset) if position_preset else None

    def calibration(place=False):
        return dict(
            intrinsics=sim.INTRINSICS if virtual else [],
            distortion=[],
            tcp_from_camera=sim.TCP_FROM_CAMERA if virtual else [],
            expected_tcp_offset=[] if virtual or not place else m.EXPECTED_TCP_OFFSET,
            plane_z_mm=(sim.PLACE_PLANE_Z_MM if place else sim.PICK_PLANE_Z_MM)
                if virtual else m.PLACE_CONTACT_Z_MM if place else 0.0,
            image_width=image_config.IMAGE_WIDTH, image_height=image_config.IMAGE_HEIGHT,
            pose_convention_verified=False,
        )

    def simulated_path(pose):
        return [dict(pose=pose, speed=sim.PATH_SPEED, acc=sim.PATH_ACC)]

    holes = c.EXPECTED_HOLES if expected_holes is None else expected_holes
    minimum = min(getattr(p, 'MIN_HOLES', holes), holes)
    return dict(version=1, calibrated=False, simulation=virtual, pieces=[dict(
        name=c.PIECE_NAME, pick_model=p.PICK_MODEL, base_model=m.BASE_MODEL,
        expected_holes=holes, min_holes=minimum, radius_mm=c.RADIUS_MM,
        ring_tolerance_mm=c.RING_TOLERANCE_MM,
        pick_path=simulated_path(sim.PICK_OBSERVE_POSE) if virtual else (preset.PICK_PATH if preset else p.PICK_PATH),
        pick_contact_z_mm=sim.PICK_PLANE_Z_MM if virtual else (preset.PICK_CONTACT_Z_MM if preset else p.PICK_CONTACT_Z_MM),
        transfer_path=simulated_path(sim.BASE_OBSERVE_POSE) if virtual else (preset.TRANSFER_PATH if preset else m.TRANSFER_PATH),
        place_contact_z_mm=sim.PLACE_PLANE_Z_MM if virtual else (preset.PLACE_CONTACT_Z_MM if preset else m.PLACE_CONTACT_Z_MM),
        loader_retreat_path=simulated_path(sim.RETREAT_POSE) if virtual else (preset.RETREAT_PATH if preset else m.RETREAT_PATH),
        pick_calibration=calibration(), place_calibration=calibration(True),
        pick_uv=dict(initial_jacobian=sim.PICK_INITIAL_JACOBIAN if virtual else p.INITIAL_JACOBIAN,
                     condition_max=p.JACOBIAN_CONDITION_MAX,
                     residual_max_px=p.RING_RESIDUAL_MAX_PX, spacing_tolerance_deg=p.ANGULAR_SPACING_TOL_DEG,
                     min_separation_px=p.MIN_HOLE_SEPARATION_PX, min_radius_px=p.MIN_RING_RADIUS_PX,
                     stability_px=p.STABILITY_THRESH_PX, gain_error_scale=p.GAIN_ERROR_SCALE,
                     near_error_px=p.NEAR_ERROR_PX, near_step_mm=p.NEAR_STEP_MM),
        pickup=policy(p), alignment=policy(m), magnetic_do=c.MAGNET_DO,
        magnetic_on=c.MAGNET_ON_VALUE, payload_loaded=c.LOADED_PAYLOAD,
        payload_empty=c.EMPTY_PAYLOAD,
    )])


def settings():
    root = Path(__file__).resolve().parents[1]
    return dict(
        mode=c.DEFAULT_MODE, workspace_dir=str(workspace()),
        service=dict(base_url=c.DETECTION_URL, timeout_s=c.DETECTION_TIMEOUT_S,
                     retries=c.DETECTION_HTTP_RETRIES, default_conf=c.DETECTION_DEFAULT_CONF),
        robot=dict(ip=c.ROBOT_IP, port=c.ROBOT_PORT, password=c.ROBOT_PASSWORD,
                   handle=c.ROBOT_HANDLE, sdk_dir=str((root / c.ROBOT_SDK_DIR).resolve()),
                   use_active_tcp=c.USE_ACTIVE_TCP, default_speed=c.ROBOT_DEFAULT_SPEED,
                   default_acc=c.ROBOT_DEFAULT_ACC),
        usb_camera=dict(device_index=c.CAMERA_INDEX, backend=c.CAMERA_BACKEND,
                        fourcc=c.CAMERA_FOURCC,
                        discard_frames=c.CAMERA_DISCARD_FRAMES,
                        best_of_frames=c.CAMERA_BEST_OF_FRAMES,
                        focus=c.CAMERA_FOCUS,
                        save_dir=str(workspace() / "captures/usb")),
        virtual_camera=dict(image_dir=str(workspace() / "images"), loop_playback=True),
        virtual_robot=dict(initial_pose=sim.INITIAL_ROBOT_POSE, motion_delay_s=sim.MOTION_DELAY_S),
    )


def _write_snapshot(path, value):
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_text(encoding="utf-8") == content:
        return path
    # 并发运行/分步启动时采用独立临时文件，避免半份配置被读取。
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
        Path(temporary).replace(path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def default_paths(mode, points, *, profile_builder=profile, profile_prefix="", position_preset=None):
    directory = workspace() / "parameters"
    if position_preset is not None and profile_builder is profile:
        config = profile(mode, points, position_preset=position_preset)
    else:
        config = profile_builder(mode, points)
    preset_prefix = f"{position_preset}-" if position_preset else ""
    profile_path = _write_snapshot(
        directory / f"{preset_prefix}{profile_prefix}{mode}-{points}-profile.json", config,
    )
    settings_path = _write_snapshot(directory / "devices.json", settings())
    # 设备快照用于下一阶段读取，包含连接信息；运行报告另有密码脱敏副本。
    return profile_path, settings_path
