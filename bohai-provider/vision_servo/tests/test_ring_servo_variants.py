"""Independent checks for shared 4/6/all control, telemetry and sparse captures."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import workflow
from loader_app.core.exceptions import ConfigError, ServiceError
from loader_app.core.types import Frame, Pose
from loader_app.session import ROOT, LoaderSession
from parameters import all_holes, common
from parameters.build import default_paths
from phase2_all_holes import UVAllHolesSession
from phase2_four_point import UVFourPointSession
from phase2_six_point import UVSixPointSession
from plot_servo_run import load_run, summarize

VARIANTS = [(4, UVFourPointSession, 3), (6, UVSixPointSession, 4), ("all", UVAllHolesSession, 14)]


@pytest.mark.parametrize("mode,controller,dimension", VARIANTS)
def test_shared_flow_keeps_full_numeric_trace_and_only_key_images(tmp_path, mode, controller, dimension):
    args = ["--mode", "virtual", "--points", str(mode), "--session", str(tmp_path / "state.json"),
            "--runs-dir", str(tmp_path / "runs"), "--no-live-plots"]
    assert workflow.main([*args, "--all"]) == 0
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf8"))
    assert state["phase"] == "complete" and state["holding"] is False
    assert state["uv_servo_points"] == mode
    directory = next(path.parent for path in (tmp_path / "runs").glob("*/metadata.json"))
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text(encoding="utf8").splitlines()]
    observations = [e for e in events if e["event"] == controller.KEY + "_servo"]
    assert len(observations) > 3
    assert all(len(e["feature_error"]) == dimension for e in observations)
    assert all(len(e["angle_errors_deg"]) == dimension - 2 for e in observations)
    assert all(len(e["ordered_holes_uv"]) == 12 for e in observations)
    initialization = next(e for e in events if e["event"] == controller.KEY + "_jacobian_initialized")
    assert np.asarray(initialization["jacobian_normalized"]).shape == (dimension, 3)
    assert np.linalg.matrix_rank(initialization["actual_probe_actions_normalized"]) == 3
    checks = [e for e in events if e["event"] == controller.KEY + "_verify"]
    assert len(checks) == 3 and all(e["verification_passed"] for e in checks)
    keys = [e for e in events if e["event"] == "keyframe_saved"]
    assert {"place_servo_start", "place_aligned", "place_verify_passed"} <= {e["reason"] for e in keys}
    assert all(Path(e["image"]).is_file() for e in keys)
    saved = [e for e in events if e["event"] == "frame_captured"]
    all_observations = [e for e in events if e["event"] == "ring_observed"]
    assert len(saved) < len(all_observations) / 2
    assert any(e["image"] is None for e in observations)  # No invented paths for unsaved frames.
    comparison = state[controller.KEY]["hole_comparison"]
    assert Path(comparison["overlay_png"]).is_file()
    with Path(comparison["errors_csv"]).open(encoding="utf-8-sig", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 12
    run = load_run(directory)
    result = summarize(run)
    assert len(result["phases"][controller.KEY + "_servo"]["final_hole_angles_deg"]) == dimension - 2
    assert len(result["placement_verification"]) == 3
    csv_rows = [r for r in run["rows"] if r["event"] == controller.KEY + "_servo"]
    assert len(json.loads(csv_rows[-1]["angle_errors_deg_json"])) == dimension - 2
    assert np.isfinite(csv_rows[-1]["hole_rms_px"])
    assert workflow.main([*args, "--all"]) == 0  # A completed session must not repeat release.


def test_all_holes_uses_unselected_holes_and_every_angle_in_acceptance():
    session = object.__new__(UVAllHolesSession)
    session.piece = SimpleNamespace(expected_holes=8)
    angles = np.arange(8) * np.pi / 4
    source_center = np.array([100., 100.])
    source = source_center + 30 * np.c_[np.cos(angles), np.sin(angles)]
    target = source_center + 50 * np.c_[np.cos(angles), np.sin(angles)]
    target[3] = source_center + 50 * np.array([np.cos(angles[3] + .01), np.sin(angles[3] + .01)])
    ring = SimpleNamespace(center=source_center)
    error = session._feature(source_center, source, ring, target)
    assert error.shape == (10,)
    assert error[5] == pytest.approx(.01)
    assert not session._is_converged(error, SimpleNamespace(position_px=1., angle_deg=.2))
    error[5] = 0
    assert session._is_converged(error, SimpleNamespace(position_px=1., angle_deg=.2))


@pytest.mark.parametrize("mode,controller,dimension", VARIANTS)
def test_angle_difference_wraps_for_each_feature(mode, controller, dimension):
    before = np.r_[0., 0., np.full(dimension - 2, np.radians(179))]
    after = np.r_[1., 2., np.full(dimension - 2, np.radians(-179))]
    delta = controller._feature_difference(after, before)
    np.testing.assert_allclose(delta, np.r_[1., 2., np.full(dimension - 2, np.radians(2))])


@pytest.mark.parametrize("degenerate", [False, True])
def test_probe_uses_measured_cross_axis_actions_not_requested_distance(degenerate):
    session = object.__new__(UVAllHolesSession)
    session.tuning = all_holes
    session.record = Mock()
    session.context = SimpleNamespace(cancelled=False, raise_if_cancelled=lambda: None, log=Mock())
    session.save_keyframe = Mock()
    robot = SimpleNamespace(pose=Pose(), get_tcp_pose=lambda: robot.pose)
    plant = np.array([[2., .1, .2], [-.2, 3., .3], [0., .1, 2.], [.1, 0., 2.]])
    response = np.zeros((3, 3)) if degenerate else np.array([[.8, .1, 0.], [.1, .9, 0.], [0., 0., .7]])
    def move(_robot, start, action, policy):
        actual = response @ action
        robot.pose = Pose(actual[0], actual[1], 0., 0., 0., actual[2])
    session.guarded_delta = move
    session._restore_probe_pose = lambda *args: setattr(robot, "pose", Pose())
    holes = np.zeros((3, 2))
    def observe(*args):
        action = np.array([robot.pose.x, robot.pose.y, robot.pose.rz])
        return Frame(np.zeros((4, 4, 3), np.uint8)), None, robot.pose, None, holes, plant @ action
    session._observe_with_association = observe
    policy = SimpleNamespace(max_step_mm=1., max_step_deg=1., position_px=1., angle_deg=np.degrees(1.))
    if degenerate:
        with pytest.raises(ServiceError, match="独立方向"):
            session._estimate_image_jacobian(robot, Pose(), np.zeros(4), None, None, holes, policy)
    else:
        measured = session._estimate_image_jacobian(robot, Pose(), np.zeros(4), None, None, holes, policy)
        np.testing.assert_allclose(measured, plant, atol=1e-10)


def test_keyframe_setting_can_restore_dense_capture(tmp_path, monkeypatch):
    cfg, devices = default_paths("virtual", "all")
    session = LoaderSession(cfg, devices, tmp_path / "session.json")
    try:
        session.data["active_step"] = "align_pick"
        a = Frame(np.zeros((8, 8, 3), np.uint8))
        b = Frame(a.image.copy())
        assert session.save_image(a, "align_pick")
        assert session.save_image(b, "align_pick") is None
        assert session.save_keyframe(b, "failure")
        monkeypatch.setattr(common, "SAVE_KEYFRAMES_ONLY", False)
        assert session.save_image(Frame(a.image.copy()), "align_pick")
    finally:
        session.close()


def test_all_mode_cannot_resume_a_six_point_placement(tmp_path):
    cfg, devices = default_paths("virtual", 6)
    session = LoaderSession(cfg, devices, tmp_path / "session.json")
    session.data["uv_servo_points"] = 6
    session.save(update_pose=False)
    session.close()
    with pytest.raises(ConfigError, match="另一种"):
        UVAllHolesSession(cfg, devices, tmp_path / "session.json")


def test_all_mode_failure_keeps_hold_and_terminal_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(all_holes, "MAX_ITERATIONS", 3)
    assert workflow.main(["--mode", "virtual", "--points", "all", "--all", "--no-save-plot",
                          "--session", str(tmp_path / "session.json"), "--runs-dir", str(tmp_path / "runs")]) == 1
    state = json.loads((tmp_path / "session.json").read_text(encoding="utf8"))
    assert state["blocked"] and state["holding"] is True
    assert not any(e.get("step") == "magnet_off" for e in state["events"])
    records = [json.loads(s) for s in next((tmp_path / "runs").glob("*/events.jsonl")).read_text(encoding="utf8").splitlines()]
    failure = next(e for e in records if e["event"] == "keyframe_saved" and e["reason"] == "align_place_failed")
    assert Path(failure["image"]).is_file()


def test_all_mode_accepts_actual_eight_hole_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "EXPECTED_HOLES", 8)
    assert workflow.main(["--mode", "virtual", "--points", "all", "--all", "--no-save-plot",
                          "--session", str(tmp_path / "state.json"), "--no-telemetry"]) == 0
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf8"))
    assert len(state["uv_all_holes"]["final_error"]["angle_errors_deg"]) == 8
    assert len(state["uv_all_holes"]["hole_comparison"]["holes"]) == 8


def test_all_mode_stops_when_target_moves_before_descent(tmp_path, monkeypatch):
    cfg, devices = default_paths("virtual", "all")
    args = SimpleNamespace(mode="virtual", points="all", piece=common.PIECE_NAME,
                           profile=cfg, settings=devices, session=tmp_path / "state.json",
                           reference=None, output_dir=tmp_path / "artifacts", save_plot=False)
    runner = workflow.WorkflowRunner(args)
    try:
        runner.run("pick")
        for step in ("transfer", "detect_base", "align_place"):
            runner.run_step(step)
        original = runner.session.vision.world_ring
        monkeypatch.setattr(runner.session.vision, "world_ring", lambda piece, stage:
                            original(piece, stage) + [8., 0., 0.] if stage == "place" else original(piece, stage))
        with pytest.raises(ServiceError):
            runner.run_step("descend_place")
        assert runner.session.data["holding"] is True and runner.session.data["blocked"]
        assert runner.session.data["phase"] == "place_aligned"
    finally:
        runner.close()


def test_all_mode_missing_hole_and_ambiguous_motion_are_rejected():
    session = object.__new__(UVAllHolesSession)
    session.piece = SimpleNamespace(expected_holes=8)
    session.tuning = all_holes
    center = np.array([100., 100.])
    angles = np.arange(8) * np.pi / 4
    holes = center + 50 * np.c_[np.cos(angles), np.sin(angles)]
    ring = SimpleNamespace(center=center, holes=holes)
    with pytest.raises(ServiceError, match="数量"):
        session._order_target_holes(ring, holes[:-1], center, holes)
    with pytest.raises(ServiceError, match="歧义"):
        session._order_target_holes(ring, holes + [100., 0.], center, holes)
    # Circular sorting can wrap at -pi/pi without losing the selected cyclic correspondence.
    ordered = session._order_target_holes(SimpleNamespace(center=center, holes=np.roll(holes, 3, axis=0)),
                                         holes, center, holes)
    np.testing.assert_allclose(ordered, holes)


def test_all_mode_independent_entries_resume_in_new_processes(tmp_path):
    def run(script, extra):
        completed = subprocess.run([sys.executable, str(ROOT / script), "--mode", "virtual",
            "--no-telemetry", *extra], cwd=tmp_path,
            capture_output=True, text=True, encoding="utf8", timeout=45,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        assert completed.returncode == 0, completed.stdout + completed.stderr
    run("phase1_pick_uv.py", ["--points", "all", "--runs-dir", str(tmp_path / "runs")])
    session = next((tmp_path / "runs").glob("*/session.json"))
    run("phase2_all_holes.py", ["--session", str(session), "--check"])
    run("phase2_all_holes.py", ["--session", str(session), "--no-save-plot"])
    state = json.loads(session.read_text(encoding="utf8"))
    assert state["phase"] == "complete" and state["uv_servo_points"] == "all"


def test_schema_two_runs_remain_readable(tmp_path):
    from loader_app.telemetry import V2_FIELDS
    (tmp_path / "metadata.json").write_text('{"schema_version": 2}', encoding="utf8")
    with (tmp_path / "samples.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=V2_FIELDS)
        writer.writeheader()
        writer.writerow(dict(event="uv_six_point_servo", angle_error_1_deg=.1, angle_error_2_deg=-.2))
    row = load_run(tmp_path)["rows"][0]
    assert row["angle_error_2_deg"] == -.2 and row["angle_errors_deg_json"] == ""


@pytest.mark.parametrize("mode,controller,dimension", VARIANTS)
def test_workflow_uses_selected_modes_plot_setting(tmp_path, monkeypatch, mode, controller, dimension):
    monkeypatch.setattr(controller.TUNING, "SAVE_PLOT", False)
    assert workflow.main(["--mode", "virtual", "--points", str(mode), "--all", "--no-telemetry",
                          "--session", str(tmp_path / "state.json")]) == 0
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf8"))
    assert "visualization_png" not in state[controller.KEY]
