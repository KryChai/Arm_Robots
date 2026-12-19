"""重组后两种 UV 流程、宏参数和无 GUI 文件输出的离线回归。"""
import ast
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest
import numpy as np

import workflow
from loader_app.core.exceptions import ConfigError
from loader_app.core.types import Pose, RunMode
from loader_app.reporting import compare_uv_holes
from loader_app.session import ROOT, STEPS, LoaderSession
from parameters import common, phase1, four_point, six_point, simulation
from parameters.build import default_paths, profile, settings
from phase1_pick_uv import run_pick_phase
from phase2_four_point import UVFourPointSession
from phase2_six_point import UVSixPointSession


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def arguments(tmp_path, points):
    return ["--mode", "virtual", "--points", str(points), "--session", str(tmp_path / "session.json"),
            "--output-dir", str(tmp_path / "artifacts"), "--runs-dir", str(tmp_path / "telemetry")]


def cli(script, args, cwd):
    result = subprocess.run([sys.executable, str(ROOT / script), "--no-telemetry", *args], cwd=cwd,
                            capture_output=True, text=True, encoding="utf-8", timeout=45,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def test_hole_comparison_scales_radius_and_preserves_center_and_rotation_errors():
    directions = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
    cover = SimpleNamespace(center=np.array([400., 300.]), radius=50.)
    cover.holes = cover.center + cover.radius * directions
    observed = SimpleNamespace(center=cover.center + [3., -4.], radius=75.)
    # A 90° rotation is deliberate here. The existing servo correspondence is supplied as-is.
    ordered_holes = observed.center + observed.radius * directions[:, [1, 0]] * [-1, 1]
    report = compare_uv_holes(cover, observed, ordered_holes)
    first = report["holes"][0]
    assert report["scale"] == 1.5 and report["center_error_px"] == 5.
    assert (first["theoretical_u_px"], first["theoretical_v_px"]) == (475., 300.)
    assert (first["delta_u_px"], first["delta_v_px"]) == (-72., 71.)
    assert first["error_px"] == pytest.approx(np.hypot(72, 71))
    assert report["rms_error_px"] == pytest.approx(np.sqrt(5**2 + 2 * 75**2))


@pytest.mark.parametrize("points", [4, 6])
def test_full_flow_exports_reference_and_finishes(tmp_path, points):
    assert workflow.main([*arguments(tmp_path, points), "--all"]) == 0
    data = read(tmp_path / "session.json")
    assert data["phase"] == "complete" and data["holding"] is False
    assert data["uv_servo_points"] == points
    # One run spans both controller contexts; logged feature error keeps the
    # algorithm's sign (held center minus base center in phase two).
    from plot_servo_run import load_run, summarize
    run=load_run(next((tmp_path/"telemetry").iterdir()))
    assert run["metadata"]["outcome"]=="reported_success"
    observations=[row for row in run["rows"] if row["event"] in
                  ("pick_servo",f"uv_{'four' if points==4 else 'six'}_point_servo")]
    assert len({row["event"] for row in observations})==2
    for row in observations:
        np.testing.assert_allclose([row["error_u_px"],row["error_v_px"]],
            [row["u_px"]-row["target_u_px"],row["v_px"]-row["target_v_px"]],atol=1e-9)
    events = data["events"]
    exported = next(i for i, e in enumerate(events) if e["event"] == "pick_uv_artifacts_saved")
    descended = next(i for i, e in enumerate(events) if e.get("step") == "descend_pick"
                     and e["event"] == "step_completed")
    assert exported < descended
    record_key = "uv_four_point" if points == 4 else "uv_six_point"
    params = four_point if points == 4 else six_point
    last = data[record_key]["final_error"]
    assert last["position_px"] <= params.POSITION_THRESH_PX
    angle = abs(last["angle_deg"]) if points == 4 else last["max_angle_deg"]
    assert angle <= params.ANGLE_THRESH_DEG
    if points == 6:
        plot = Path(data[record_key]["visualization_png"])
        assert cv2.imread(str(plot)).shape == (900, 1250, 3)
        comparison = data[record_key]["hole_comparison"]
        overlay = cv2.imdecode(np.fromfile(comparison["overlay_png"], dtype=np.uint8), cv2.IMREAD_COLOR)
        assert overlay is not None and overlay.shape[:2] == (simulation.IMAGE_HEIGHT, simulation.IMAGE_WIDTH)
        with Path(comparison["errors_csv"]).open(encoding="utf-8-sig", newline="") as stream:
            holes = list(csv.DictReader(stream))
        assert [int(row["hole"]) for row in holes] == list(range(1, common.EXPECTED_HOLES + 1))
        assert max(float(row["error_px"]) for row in holes) == comparison["max_error_px"]
        assert any(row["event"] == "uv_six_point_hole_comparison" for row in run["rows"])
        rows = run["rows"]
        phase = summarize(run)["phases"]["uv_six_point_servo"]
        np.testing.assert_allclose(phase["final_hole_angles_deg"], last["angle_errors_deg"])
        checks = [row for row in rows if row["event"] == "uv_six_point_verify"]
        assert [row["stable_count"] for row in checks] == [1, 2, 3]
        assert all(row["verification_passed"] == 1 for row in checks)
        moves = [row for row in rows if row["event"] == "uv_six_point_control"]
        updates = [row for row in rows if row["event"] == "uv_six_point_jacobian_update"]
        assert len(moves) == len(updates) > 0
        np.testing.assert_allclose([row["dyaw_deg"] for row in moves],
                                   [row["actual_dyaw_deg"] for row in updates], atol=1e-8)
        assert any(np.isfinite(row["jacobian_condition"]) for row in updates)
        assert sum(row["event"] == "uv_six_point_jacobian_probe" for row in rows) == 3
    # 已完成的会话不重复执行磁吸动作。
    assert workflow.main([*arguments(tmp_path, points), "--all"]) == 0
    assert read(tmp_path / "session.json")["events"] == events


@pytest.mark.parametrize(("points", "levelled"), [(4, False), (6, True)])
def test_return_cycles_release_only_at_each_original_pick_pose(tmp_path, points, levelled, monkeypatch):
    from loader_app.return_cycle import MotionStart

    args = [*arguments(tmp_path, points), "--return-cycles", "2", "--no-save-plot"]
    return_points = []
    move = MotionStart.move_to

    def collect_return_point(point, session, robot, **options):
        return_points.append(point.pose.as_list()[:3])
        move(point, session, robot, **options)

    monkeypatch.setattr(MotionStart, "move_to", collect_return_point)
    if levelled:
        waypoint = [5., -5., 250.]
        configured = profile("virtual", points)
        configured["pieces"][0]["place_descent_waypoint_xyz"] = waypoint
        profile_path = tmp_path / "with-waypoint.json"
        profile_path.write_text(json.dumps(configured), encoding="utf-8")
        args.extend(["--auto-level", "--profile", str(profile_path)])
    assert workflow.main(args) == 0
    data = read(tmp_path / "session.json")
    assert data["phase"] == "complete" and not data["holding"] and not data["blocked"]
    batch = data["return_cycles"]
    assert batch["completed"] == batch["requested"] == 2
    assert len({result["uv_reference_json"] for result in batch["results"]}) == 2
    events = data["events"]
    pickup = [event for event in events if event["event"] == "magnet_output" and event["holding"]]
    drops = [event for event in events if event["event"] == "magnet_output" and not event["holding"]]
    destinations = [event for event in events if event["event"] == "return_cycle_destination_reached"]
    assert len(pickup) == len(drops) == len(destinations) == 2
    for grab, drop, destination, result in zip(pickup, drops, destinations, batch["results"], strict=True):
        assert destination["holding"] and destination["stage"] == "place_contact"
        assert grab["time"] < destination["time"] < drop["time"]
        assert drop["put_back"] and drop["pose"] == pytest.approx(grab["pose"])
        assert result["release_pose"] == pytest.approx(grab["pose"])
        assert result["return_pose"][2] > result["release_pose"][2]
    assert not any(event.get("step") in {"magnet_off", "retreat"} for event in events)
    if levelled:
        assert sum(np.allclose(point, waypoint) for point in return_points) == 2


def test_return_cycle_motion_failure_keeps_magnet_on_and_stops_batch(tmp_path, monkeypatch):
    from loader_app.core.exceptions import ServiceError
    from loader_app.return_cycle import MotionStart

    move = MotionStart.move_to
    visited = []

    def fail_during_return(point, session, robot, **options):
        if visited:
            raise ServiceError("模拟返程运动失败")
        visited.append(point.pose)
        move(point, session, robot, **options)

    monkeypatch.setattr(MotionStart, "move_to", fail_during_return)
    args = [*arguments(tmp_path, 6), "--no-save-plot"]
    assert workflow.main([*args, "--return-cycles", "2"]) == 1
    data = read(tmp_path / "session.json")
    assert data["blocked"] and data["holding"] and data["return_cycles"]["completed"] == 0
    assert data["outputs"][str(common.MAGNET_DO)] == common.MAGNET_ON_VALUE
    assert sum(event["event"] == "return_cycle_started" for event in data["events"]) == 1
    assert workflow.main([*args, "--all"]) == 1
    assert workflow.main([*args, "--recover"]) == 1


@pytest.mark.parametrize("rotary", [False, True])
@pytest.mark.parametrize("points", [4, 6])
def test_independent_stage_entries_from_other_cwd(tmp_path, points, rotary):
    pick_script = "rotary_magnet_pick.py" if rotary else "phase1_pick_uv.py"
    cli(pick_script, ["--mode", "virtual", "--points", str(points),
                             "--runs-dir", str(tmp_path / "telemetry")], tmp_path)
    handoff = next((tmp_path / "telemetry").glob("*/session.json"))
    picked = read(handoff)
    assert picked["phase"] == "holding_lifted" and picked["holding"] is True
    phase2 = "phase2_four_point.py" if points == 4 else "phase2_six_point.py"
    if rotary:
        phase2 = "rotary_" + phase2
    place_args = ["--mode", "virtual", "--session", str(handoff)]
    cli(phase2, [*place_args, "--check"], tmp_path)
    cli(phase2, place_args, tmp_path)
    placed = read(handoff)
    assert placed["phase"] == "complete"
    if rotary:
        event, = (entry for entry in placed["events"]
                  if entry["event"] == "place_descent_waypoint_reached")
        assert event["placeholder"] is True
        assert event["target_pose"] == placed["place_aligned_pose"]


@pytest.mark.parametrize("levelled", [False, True])
def test_place_descent_uses_taught_waypoint_and_preserves_aligned_contact(levelled):
    aligned = Pose(100., 200., 300., 10., 180., 5.)
    taught = [115., 206., 180.]
    actual = aligned
    moves = []
    events = []
    robot = SimpleNamespace(get_tcp_pose=lambda: actual)
    session = LoaderSession.__new__(LoaderSession)
    session.data = {"place_aligned_pose": aligned.as_list()}
    session.piece = SimpleNamespace(place_contact_z_mm=50., place_descent_waypoint_xyz=taught)
    session.level_config = SimpleNamespace(camera_rotation=np.eye(3)) if levelled else None
    session.verify_place = lambda _: events.append("verify")
    session.record = lambda event, **kwargs: events.append((event, kwargs))

    def move(point, **kwargs):
        nonlocal actual
        actual = Pose.from_sequence(point)
        moves.append(point)

    session.level_runtime = SimpleNamespace(move=move) if levelled else None
    session.path = lambda _, path: move(path[0].pose)
    session._descend_place(robot)

    waypoint_pose = [*taught, aligned.rx, aligned.ry, aligned.rz]
    assert events == ["verify", ("place_descent_waypoint_reached", {
        "target_pose": waypoint_pose, "actual_pose": waypoint_pose, "placeholder": False,
    })]
    assert moves.count(waypoint_pose) == 1
    assert all(point[3:] == aligned.as_list()[3:] for point in moves)
    assert moves[-1] == pytest.approx(session._place_contact_pose(aligned).as_list())
    positions = [aligned.as_list()[:3], *[point[:3] for point in moves]]
    assert np.linalg.norm(np.diff(positions, axis=0), axis=1).max() <= common.Z_LINE_SEGMENT_MM


@pytest.mark.parametrize("points", [4, 6])
def test_cover_and_rotary_use_their_placement_target_models(points):
    from rotary_magnet_pick import rotary_profile

    cover = profile("virtual", points)["pieces"][0]
    rotary = rotary_profile("virtual", points)["pieces"][0]
    assert cover["base_model"] == "hole7_mid_on_base_circle_fit"
    assert rotary["base_model"] == "base_hole_circle_fit"
    assert rotary["pick_model"] == "usb_hole11_on_table_circle_fit"
    assert rotary["name"] == "回转工件"
    assert rotary["expected_holes"] == 8


@pytest.mark.parametrize("points", [4, 6])
def test_each_step_in_separate_process(tmp_path, points):
    args = arguments(tmp_path, points)
    for step, _, _, after in STEPS:
        cli("run_step.py", [*args, "--step", step, "--no-save-plot"], tmp_path)
        assert read(tmp_path / "session.json")["phase"] == after
    assert not (tmp_path / "session.json.lock").exists()


@pytest.mark.parametrize("points", [4, 6])
def test_modules_and_partial_pick_resume(tmp_path, points):
    args = arguments(tmp_path, points)
    assert workflow.main([*args, "--step", "move_pick"]) == 0
    assert workflow.main([*args, "--module", "pick"]) == 0
    assert read(tmp_path / "session.json")["phase"] == "holding_lifted"
    assert workflow.main([*args, "--module", "place", "--no-save-plot"]) == 0
    assert read(tmp_path / "session.json")["phase"] == "complete"


@pytest.mark.parametrize("points", [4, 6])
def test_nonconvergence_preserves_magnetic_hold(tmp_path, points, monkeypatch):
    params = four_point if points == 4 else six_point
    monkeypatch.setattr(params, "MAX_ITERATIONS", params.STABLE_FRAMES)
    assert workflow.main([*arguments(tmp_path, points), "--all", "--no-save-plot"]) == 1
    data = read(tmp_path / "session.json")
    assert data["blocked"] and data["holding"] is True
    assert data["phase"] == "base_observed"
    assert not any(e.get("step") == "magnet_off" for e in data["events"])


@pytest.mark.parametrize("points", [4, 6])
def test_virtual_reference_not_accepted_by_real_controller(tmp_path, points):
    cfg, devices = default_paths("virtual", points)
    picked = LoaderSession(cfg, devices, tmp_path / "session.json")
    try:
        reference = run_pick_phase(picked, tmp_path / "artifacts")
    finally:
        picked.close()
    controller = UVFourPointSession if points == 4 else UVSixPointSession
    session = controller(cfg, devices, tmp_path / "session.json")
    try:
        session.load_uv_reference(reference)
        session.context.settings.mode = RunMode.REAL
        with pytest.raises(ConfigError, match="真机第一阶段圆心"):
            session.load_uv_reference(reference)
    finally:
        session.close()


def test_macro_values_feed_config_and_invalid_tuning_blocks_hardware(tmp_path, monkeypatch):
    monkeypatch.setattr(phase1, "POSITION_THRESH_PX", 1.7)
    monkeypatch.setattr(four_point, "POSITION_THRESH_PX", 0.7)
    monkeypatch.setattr(six_point, "POSITION_THRESH_PX", 0.9)
    monkeypatch.setattr(common, "ROBOT_IP", "192.0.2.12")
    assert profile("virtual", 4)["pieces"][0]["pickup"]["position_px"] == 1.7
    assert profile("virtual", 4)["pieces"][0]["alignment"]["position_px"] == 0.7
    assert profile("virtual", 6)["pieces"][0]["alignment"]["position_px"] == 0.9
    assert settings()["robot"]["ip"] == "192.0.2.12"
    monkeypatch.setattr(four_point, "PROBE_XY_MM", 0)
    from loader_app.hardware.virtual_robot import VirtualRobot
    monkeypatch.setattr(VirtualRobot, "connect", lambda *_: pytest.fail("配置无效不应连接设备"))
    assert workflow.main([*arguments(tmp_path, 4), "--all"]) == 1
    assert not (tmp_path / "session.json").exists()


def test_no_gui_imports_or_window_calls():
    forbidden_modules = {"PySide6", "PyQt5", "PyQt6", "tkinter"}
    forbidden_calls = {"namedWindow", "imshow", "waitKey", "destroyWindow", "destroyAllWindows"}
    files = list((ROOT / "loader_app").rglob("*.py")) + list(ROOT.glob("*.py"))
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] not in forbidden_modules, path
            elif isinstance(node, ast.Import):
                assert not any(a.name.split(".")[0] in forbidden_modules for a in node.names), path
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in forbidden_calls, path


def test_every_user_macro_has_comment_and_documentation():
    documents = {
        "common": "公共与仿真参数说明.md", "simulation": "公共与仿真参数说明.md",
        "phase1": "第一阶段取件使用说明.md", "four_point": "四点伺服算法使用说明.md",
        "six_point": "六点伺服算法使用说明.md", "all_holes": "全部孔伺服算法使用说明.md",
    }
    for module, document in documents.items():
        source = (ROOT / "parameters" / f"{module}.py").read_text(encoding="utf-8")
        documentation = (ROOT / "docs" / document).read_text(encoding="utf-8")
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign):
                name = node.targets[0].id
                assert name.isupper()
                assert "#" in source.splitlines()[node.end_lineno - 1], name
                assert f"`{name}`" in documentation, name


def test_real_defaults_rejected_before_hardware(tmp_path, monkeypatch):
    from loader_app.hardware.real_robot import RealRobot
    from loader_app.hardware.usb_camera import USBCamera
    from parameters import six_point
    # 现场参数已填写，这里临时清空搬运路径以模拟未完成的真机配置。
    monkeypatch.setattr(six_point, "TRANSFER_PATH", [])
    monkeypatch.setattr(RealRobot, "connect", lambda *_: pytest.fail("不得连接机器人"))
    monkeypatch.setattr(USBCamera, "open", lambda *_: pytest.fail("不得连接相机"))
    assert workflow.main(["--mode", "real", "--points", "6", "--all",
                          "--session", str(tmp_path / "field.json")]) == 1
    assert not (tmp_path / "field.json").exists()


@pytest.mark.parametrize("points", [4, 6])
def test_base_drift_before_descent_keeps_hold(tmp_path, points, monkeypatch):
    cfg, devices = default_paths("virtual", points)
    args = SimpleNamespace(mode="virtual", points=points, piece=common.PIECE_NAME,
                           profile=cfg, settings=devices, session=tmp_path / "session.json",
                           reference=None, output_dir=tmp_path / "artifacts", save_plot=False)
    runner = workflow.WorkflowRunner(args)
    try:
        runner.run("pick")
        for step in ("transfer", "detect_base", "align_place"):
            runner.run_step(step)
        session = runner.session
        original = session.vision.world_ring
        import numpy as np
        monkeypatch.setattr(session.vision, "world_ring", lambda piece, stage:
                            original(piece, stage) + np.array([10, 0, 0])
                            if stage == "place" else original(piece, stage))
        from loader_app.core.exceptions import ServiceError
        with pytest.raises(ServiceError):
            runner.run_step("descend_place")
        data = read(tmp_path / "session.json")
        assert data["phase"] == "place_aligned" and data["holding"] is True
        assert not any(e.get("step") == "magnet_off" for e in data["events"])
    finally:
        runner.close()


@pytest.mark.parametrize("points", [4, 6])
def test_missing_hold_rejected_before_connecting_place_robot(tmp_path, points, monkeypatch):
    cfg, devices = default_paths("virtual", points)
    args = SimpleNamespace(mode="virtual", points=points, piece=common.PIECE_NAME,
                           profile=cfg, settings=devices, session=tmp_path / "session.json",
                           reference=None, output_dir=tmp_path / "artifacts", save_plot=False)
    runner = workflow.WorkflowRunner(args)
    try:
        runner.run("pick")
        runner.session.data["holding"] = False
        runner.session.save(update_pose=False)
        from loader_app.hardware.virtual_robot import VirtualRobot
        from loader_app.core.exceptions import ServiceError
        monkeypatch.setattr(VirtualRobot, "connect", lambda *_: pytest.fail("未确认持件不能连接"))
        with pytest.raises(ServiceError, match="持件"):
            runner.run_step("transfer")
    finally:
        runner.close()
