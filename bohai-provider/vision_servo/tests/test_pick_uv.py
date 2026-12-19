"""Pixel-only pickup regression: no SDK, server or physical devices."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from loader_app.core.exceptions import ConfigError, ServiceError
from loader_app.core.types import Pose, RobotRole
from loader_app.hardware.virtual_robot import VirtualRobot
from loader_app.config.settings import VirtualRobotSettings
from loader_app.pick_uv import fit_pixel_ring, image_center, validate_pick_uv
from loader_app.profile import PickUVPolicy
from loader_app.session import LoaderSession, write_json
from parameters.build import profile, settings
from phase1_pick_uv import run_pick_phase
from phase2_four_point import UVFourPointSession
from phase2_six_point import UVSixPointSession


def circle(center=(400., 300.), radius=100.):
    angles = np.arange(12) * np.pi / 6
    return np.array(center) + radius * np.column_stack([np.cos(angles), np.sin(angles)])


def test_complete_pixel_circle_is_fit_invariant_to_detection_order():
    points = circle((405., 290.))[np.random.default_rng(2).permutation(12)]
    ring = fit_pixel_ring(points, 12, 800, 600, PickUVPolicy())
    np.testing.assert_allclose(ring.center, [405., 290.], atol=1e-8)
    assert ring.radius == pytest.approx(100.) and ring.residual < 1e-8


@pytest.mark.parametrize("kind", ["missing", "duplicate", "nan", "outside", "collinear", "radial", "spacing"])
def test_bad_ring_observations_are_rejected(kind):
    points = circle()
    if kind == "missing": points = points[:-1]
    if kind == "duplicate": points[1] = points[0]
    if kind == "nan": points[1, 0] = np.nan
    if kind == "outside": points[1, 0] = 801
    if kind == "collinear": points = np.column_stack([np.arange(12) * 10 + 200, np.ones(12) * 300])
    if kind == "radial": points[1] += [30, 0]
    if kind == "spacing":
        angles = np.radians([0, 10, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330])
        points = [400, 300] + 100 * np.column_stack([np.cos(angles), np.sin(angles)])
    with pytest.raises(ServiceError):
        fit_pixel_ring(points, 12, 800, 600, PickUVPolicy())


def test_cocircular_screw_between_holes_is_filtered():
    # 圆环上有一颗与孔位同圆的内六角螺钉，正好落在两个孔中间。
    ring = circle((400., 300.), 100.)
    screw = np.array([400., 300.]) + 100. * np.array([np.cos(np.radians(22.5)), np.sin(np.radians(22.5))])
    fitted = fit_pixel_ring(np.vstack([ring, screw]), 12, 800, 600, PickUVPolicy())
    np.testing.assert_allclose(fitted.center, [400., 300.], atol=1e-6)
    assert fitted.radius == pytest.approx(100.) and fitted.holes.shape == (12, 2)


def test_off_ring_extra_detection_is_filtered():
    fitted = fit_pixel_ring(np.vstack([circle((400., 300.), 100.), [[420., 320.]]]), 12, 800, 600,
                            PickUVPolicy())
    np.testing.assert_allclose(fitted.center, [400., 300.], atol=1e-6)
    assert fitted.holes.shape == (12, 2)


def test_missing_hole_with_extra_points_still_rejected():
    # 少一个孔再补两个干扰点：不存在 12 点等角子集，必须继续拒绝。
    ring = circle((400., 300.), 100.)[:-1]
    offsets = np.radians([15., 45.])
    extras = np.array([400., 300.]) + 100. * np.column_stack([np.cos(offsets), np.sin(offsets)])
    with pytest.raises(ServiceError, match="均匀分布"):
        fit_pixel_ring(np.vstack([ring, extras]), 12, 800, 600, PickUVPolicy())


def test_partial_ring_is_fitted_once_min_holes_reached():
    # 只检出 8 个孔（少于标准 12 个）时，用现有孔位拟合整圆，圆心仍然正确。
    ring = fit_pixel_ring(circle((400., 300.), 100.)[:8], 12, 800, 600, PickUVPolicy(), 8)
    np.testing.assert_allclose(ring.center, [400., 300.], atol=1e-6)
    assert ring.radius == pytest.approx(100.) and len(ring.holes) == 8


def test_partial_ring_below_min_holes_is_rejected():
    with pytest.raises(ServiceError, match="至少需要 8"):
        fit_pixel_ring(circle((400., 300.), 100.)[:7], 12, 800, 600, PickUVPolicy(), 8)


@pytest.fixture
def uncalibrated_real_session(tmp_path, monkeypatch, usb_video_input):
    # Keep the fake camera response and its configured Jacobian in the same coordinates.
    camera_jacobian = np.diag([-2., 2.])
    cfg = profile("real", 6)
    piece = cfg["pieces"][0]
    piece["pick_path"] = [{"pose": [100, 20, 50], "speed": 10, "acc": 20}]
    piece["pick_contact_z_mm"] = 10.
    piece["pick_uv"]["initial_jacobian"] = [[-2., 0.], [0., 2.]]  # Synthetic plant response, independent of site defaults.
    piece["radius_mm"] = 0.  # No physical radius is available or needed.
    piece["pick_uv"]["initial_jacobian"] = camera_jacobian.tolist()
    for key in ("pick_calibration", "place_calibration"):
        piece[key]["intrinsics"] = []
        piece[key]["tcp_from_camera"] = []
        piece[key]["image_width"], piece[key]["image_height"] = 3840, 2160
    cfg_path, device_path = tmp_path / "profile.json", tmp_path / "devices.json"
    device = settings()
    device["usb_camera"].update(discard_frames=0, best_of_frames=1)
    write_json(cfg_path, cfg); write_json(device_path, device)
    session = LoaderSession(cfg_path, device_path, tmp_path / "session.json", mode="real")
    robot = VirtualRobot(VirtualRobotSettings(initial_pose=[0, 0, 100, 0, 0, 0]))
    robot.connect()
    robot.get_tcp_offset = lambda: [0.] * 6
    session.context._robots[RobotRole.LOADER] = robot
    monkeypatch.setattr(session.context, "get_robot", lambda *a, **kw: robot)
    monkeypatch.setattr(session.context, "wait", lambda *a, **kw: None)
    state = {"frames": 0, "drift": np.zeros(2), "jacobian": camera_jacobian}

    def read_frame():
        state["frames"] += 1
        return True, np.full((2160, 3840, 3), state["frames"] % 255, np.uint8)

    _, stream = usb_video_input
    stream.read.side_effect = read_frame

    def detect(*args):
        pose = robot.get_tcp_pose()
        center = image_center(3840, 2160) + state["jacobian"] @ (np.array([pose.x, pose.y]) - [104., 18.]) + state["drift"]
        detections = [SimpleNamespace(center=tuple(point), center_x=point[0], center_y=point[1], confidence=.99) for point in circle(center)]
        # Deliberately inconsistent backend circle: the controller fits all holes itself.
        return SimpleNamespace(detections=detections, circle=SimpleNamespace(center=(1., 1.), radius=1.))

    client = SimpleNamespace(health=lambda: True, detect_image=detect)
    monkeypatch.setattr(session.context, "get_detection_client", lambda: client)
    forbidden = Mock(side_effect=AssertionError("real pickup must not construct a calibrated camera"))
    monkeypatch.setattr("loader_app.scene.PlaneCamera", forbidden)
    monkeypatch.setattr("loader_app.geometry.PlaneCamera", forbidden)
    try:
        yield session, robot, state, cfg_path, device_path
    finally:
        session.close()


def test_real_pickup_without_any_camera_calibration_saves_same_frame(uncalibrated_real_session, tmp_path, monkeypatch):
    session, robot, state, cfg, devices = uncalibrated_real_session
    joint_move = Mock(side_effect=robot.move)
    monkeypatch.setattr(robot, "move_tcp_joint", joint_move)
    monkeypatch.setattr(robot, "move", Mock(side_effect=AssertionError("pickup uses joint interpolation")))
    path = run_pick_phase(session, tmp_path / "artifacts")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert session.data["phase"] == "holding_lifted" and session.data["holding"] is True
    assert robot.get_tcp_pose().z == 50
    targets = [call.args[0] for call in joint_move.call_args_list]
    assert targets[0].as_list() == [100, 20, 50, 0, 0, 0]
    assert min(target.z for target in targets) == 10
    assert targets[-1].z == 50
    assert payload["schema_version"] == 2 and payload["hole_count"] == 12
    assert payload["ring_center_source"] == "client_pixel_ring_fit"
    assert payload["alignment_error_px"] <= 1.
    assert payload["radius_px"] == pytest.approx(100.)
    assert "radius_mm" not in payload and "center_tool" not in session.data["picked"]
    np.testing.assert_array_equal(cv2.imread(payload["image_path"]), cv2.imread(payload["artifact_capture_image_path"]))
    moves = [e for e in session.data["events"] if e["event"] == "pick_servo"]
    assert all(e["pose"][2:] == [50., 0., 0., 0.] for e in moves)
    for controller in (UVFourPointSession, UVSixPointSession):
        with_session = controller(cfg, devices, session.session_path, mode="real")
        try:
            with_session.load_uv_reference(path)
            assert with_session.picked().radius_px == pytest.approx(100.)
            tampered = dict(payload, session_id="another-session")
            foreign = tmp_path / "foreign.json"; write_json(foreign, tampered)
            with pytest.raises(ConfigError, match="会话"):
                with_session.load_uv_reference(foreign)
        finally:
            with_session.close()


def test_final_frame_drift_blocks_descent_and_magnet(uncalibrated_real_session):
    session, robot, state, *_ = uncalibrated_real_session
    for step in ("move_pick", "detect_pick", "align_pick"):
        session.run_step(step)
    state["drift"] = np.array([10., 0.])
    with pytest.raises(RuntimeError, match="最终留档帧"):
        session.run_step("descend_pick")
    assert robot.get_tcp_pose().z == 50 and not robot.outputs
    assert session.data["phase"] == "pick_aligned" and session.data["blocked"]


def test_configured_coupled_xy_response_is_used_without_changing_z_orientation(uncalibrated_real_session, tmp_path):
    session, robot, state, *_ = uncalibrated_real_session
    matrix = np.array([[-2., .4], [.3, 2.5]])
    state["jacobian"] = matrix
    session.piece.pick_uv.initial_jacobian = matrix.tolist()
    run_pick_phase(session, tmp_path / "artifacts")
    errors = [e for e in session.data["events"] if e["event"] == "pick_servo"]
    assert len(errors) > 3
    for observation in errors:
        np.testing.assert_array_equal(observation["jacobian_px_per_mm"], matrix)
        assert observation["pose"][2:] == [50., 0., 0., 0.]
    assert np.linalg.norm(errors[-1]["error_px"]) <= 1.


def test_singular_initial_jacobian_rejected_before_device_access(uncalibrated_real_session, monkeypatch):
    session, *_ = uncalibrated_real_session
    session.piece.pick_uv.initial_jacobian = [[0., 0.], [0., 0.]]
    monkeypatch.setattr(session.context, "get_robot", Mock(side_effect=AssertionError("must not connect")))
    monkeypatch.setattr(session.context, "get_camera", Mock(side_effect=AssertionError("must not capture")))
    with pytest.raises(ConfigError, match="INITIAL_JACOBIAN"):
        session.run_step("move_pick")


def test_vertical_move_uses_cartesian_linear_interface(uncalibrated_real_session, monkeypatch):
    session, robot, *_ = uncalibrated_real_session
    robot._pose = Pose(10, 20, 50, 1, 2, 3)
    monkeypatch.setattr(robot, "move_tcp_joint", Mock(side_effect=AssertionError("no joint interpolation")))
    session.move_z(robot, 10)
    assert robot.get_tcp_pose().as_list() == [10, 20, 10, 1, 2, 3]
