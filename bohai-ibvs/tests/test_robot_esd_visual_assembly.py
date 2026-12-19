"""视觉装配流程测试：以模拟 SDK、相机和检测响应验证，不连接硬件。"""

import contextlib
import importlib
import io
import sys
import threading
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
import basestruct
import circle_center_servo  # Keep exception/client identity outside temporary sys.modules patches.


fake_sdk = types.ModuleType("cgxiapi")
fake_esd = types.ModuleType("electric_screwdriver")
fake_esd.ElectricScrewdriver = type("ElectricScrewdriver", (), {})
with patch.dict(sys.modules, {"cgxiapi": fake_sdk, "electric_screwdriver": fake_esd}):
    task_module = importlib.import_module("robot_esd_pick_assembly_task")


class _RobotFixture(unittest.TestCase):
    def setUp(self):
        self.stdout = contextlib.redirect_stdout(io.StringIO())
        self.stdout.__enter__()
        self.addCleanup(self.stdout.__exit__, None, None, None)
        self.task = task_module.RobotESDPickAssemblyTask(123, Mock())
        self.tcp = [100.0, 200.0, 300.0, 10.0, 20.0, 30.0]
        self.joints = [0.0] * 6
        self.tcp_offset = [10.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.pending_tcp = None
        self.motion_code = 0
        self.line_motion_code = 0
        self.ik_code = 0
        self.update_feedback = True
        self.joint_motion_tcp = [510.0, -735.0, 150.0, 91.0, -88.0, 89.0]
        self.robot_mode = basestruct.RobotModes.Enable
        self.motion_targets = []
        self.camera = Mock()

        fake_sdk.cr_get_robotStateData = Mock(side_effect=self._get_state)
        fake_sdk.cr_get_currentTCPmsg = Mock(side_effect=self._get_tcp_offset)
        fake_sdk.cr_TcpToFlangePose = Mock(side_effect=self._tcp_to_flange)
        fake_sdk.cr_kineInverse = Mock(side_effect=self._inverse)
        fake_sdk.cr_kineForward = Mock(side_effect=self._forward)
        fake_sdk.cr_move_joint = Mock(side_effect=self._move_joint)
        fake_sdk.cr_move_line = Mock(side_effect=self._move_line)
        fake_sdk.cr_create_robot = Mock(side_effect=AssertionError("不得重新连接机械臂"))
        fake_sdk.cr_destroy_robot = Mock(side_effect=AssertionError("不得销毁已有句柄"))

        self._patch(task_module.time, "sleep", return_value=None)
        self._patch(task_module.ibvs, "trigger_autofocus", return_value=None)  # Hardware focus tested separately.
        self._patch(task_module.ibvs, "cap", None)
        self._patch(task_module.ibvs, "init_camera", side_effect=self._open_camera)
        self.capture = self._patch(task_module.ibvs, "capture_one_image", return_value="mock.jpg")
        self.detect = self._patch(task_module.ibvs, "detect_hole", return_value=(1920.0, 1080.0, 0.9))
        self.imread = self._patch(
            task_module.ibvs.cv2, "imread", return_value=types.SimpleNamespace(shape=(2160, 3840, 3))
        )
        self._patch(task_module.ibvs, "J", np.array([[0.0, 10.0], [10.0, 0.0]]))
        self._patch(task_module.ibvs, "SERVO_GAIN", 0.1)
        self._patch(task_module.ibvs, "SERVO_MODE", "fixed")  # Preserve historical baseline checks.
        self._patch(task_module.ibvs, "ALIGN_TOL_PX", 2.0)  # Baseline cases predate the 10 px handoff.
        # Existing cases exercise the original coarse-only baseline explicitly.
        self._patch(task_module.ibvs, "FINE_ENABLED", False)
        self._patch(task_module.ibvs, "VISUALIZATION_ENABLED", False)

    def _patch(self, target, name, *args, **kwargs):
        patcher = patch.object(target, name, *args, **kwargs)
        result = patcher.start()
        self.addCleanup(patcher.stop)
        return result

    def _open_camera(self, cam_index):
        task_module.ibvs.cap = self.camera
        return True

    def _get_state(self, handle, pointer):
        self.assertEqual(handle, 123)
        state = pointer._obj
        state.tcpActualPose = tuple(self.tcp)
        state.jointActualPos = tuple(self.joints)
        state.robotMode = self.robot_mode
        state.robotMoveStatus = False
        return basestruct.CRresult(0)

    def _get_tcp_offset(self, handle, pointer):
        pointer._obj.tcpOffset = tuple(self.tcp_offset)
        pointer._obj.tcpName = b"assembly_tool"
        return basestruct.CRresult(0)

    def _tcp_to_flange(self, tcp, offset, output):
        self.pending_tcp = list(tcp)
        # 模拟一个非零工具平移，验证运动确实经过 TCP -> 法兰转换。
        output[:] = [value - shift for value, shift in zip(tcp, offset)]
        return basestruct.CRresult(0)

    def _inverse(self, handle, flange, reference_joints, output):
        output[:] = flange
        return basestruct.CRresult(self.ik_code)

    def _forward(self, handle, joints, output):
        output[:] = [value - shift for value, shift in zip(self.tcp, self.tcp_offset)]
        return basestruct.CRresult(0)

    def _move_joint(self, handle, parameters, is_block):
        self.assertEqual(handle, 123)
        self.assertEqual(is_block, 1)
        self.motion_targets.append(list(self.pending_tcp) if self.pending_tcp is not None else None)
        if self.motion_code == 0 and self.update_feedback:
            self.tcp = list(self.pending_tcp if self.pending_tcp is not None else self.joint_motion_tcp)
            self.joints = list(parameters.jointpos)
        return basestruct.CRresult(self.motion_code)

    def assert_resources_released(self):
        self.camera.release.assert_called_once()
        self.assertIsNone(task_module.ibvs.cap)
        fake_sdk.cr_create_robot.assert_not_called()
        fake_sdk.cr_destroy_robot.assert_not_called()

    def _move_line(self, handle, parameters, is_block):
        self.assertEqual(handle, 123)
        self.assertEqual(is_block, 1)
        if self.line_motion_code == 0 and self.update_feedback:
            self.tcp = list(parameters.pose)
        return basestruct.CRresult(self.line_motion_code)


class VisualAssemblyTests(_RobotFixture):
    def test_assembly_z_is_absolute_and_preserves_actual_xy_and_orientation(self):
        self.tcp = [512.3, -800.4, 151.7, 90.0, -88.51, 90.0]
        self.tcp_offset = [12.0, -8.0, 100.0, 1.0, 2.0, 3.0]
        before = list(self.tcp)

        self.assertTrue(self.task.move_to_assembly_z(target_z=134.89, speed=5, acc=5))

        fake_sdk.cr_move_line.assert_called_once()
        parameters = fake_sdk.cr_move_line.call_args.args[1]
        self.assertEqual(list(parameters.pose), [before[0], before[1], 134.89, *before[3:]])
        self.assertEqual(self.tcp, list(parameters.pose))
        self.assertEqual(parameters.coordinateType.value, basestruct.CoordinateType.baseCoordinate)
        self.assertEqual(parameters.tcpID, -1)
        self.assertEqual(list(parameters.tcpOffset), self.tcp_offset)
        self.assertEqual(list(parameters.speed), [5.0] * 6)
        self.assertEqual(list(parameters.acc), [5.0] * 6)
        fake_sdk.cr_move_joint.assert_not_called()
        fake_sdk.cr_TcpToFlangePose.assert_not_called()
        fake_sdk.cr_kineInverse.assert_not_called()

    def test_assembly_z_line_command_failure_returns_failure(self):
        before = list(self.tcp)
        self.line_motion_code = basestruct.CRresult.move_error
        self.assertFalse(self.task.move_to_assembly_z())
        self.assertEqual(self.tcp, before)
        fake_sdk.cr_move_line.assert_called_once()

    def test_assembly_z_requires_actual_tcp_arrival_after_success_response(self):
        self.update_feedback = False
        self._patch(task_module.time, "monotonic", side_effect=[0.0, 0.0, 11.0])
        self.assertFalse(self.task.move_to_assembly_z())
        fake_sdk.cr_move_line.assert_called_once()

    def test_invalid_assembly_z_does_not_issue_motion(self):
        self.assertFalse(self.task.move_to_assembly_z(float("nan")))
        fake_sdk.cr_move_line.assert_not_called()

    def test_align_then_offset_uses_aligned_pose_and_preserves_orientation(self):
        initial_tcp = list(self.tcp)
        self.detect.side_effect = [
            (1820.0, 1180.0, 0.9), (1920.0, 1080.0, 0.9),  # 两轮闭环检测。
            (1920.0, 1080.0, 0.9), None,  # ALIGN、OFFSET 各自留图的检测。
        ]
        offset = [12.0, -7.0, -20.0]

        self.assertTrue(self.task.move_to_assembly_position(offset, camera_index=2))

        self.assertEqual(len(self.motion_targets), 2)
        aligned_tcp, assembly_tcp = map(np.array, self.motion_targets)
        correction = aligned_tcp[:2] - initial_tcp[:2]
        self.assertAlmostEqual(np.linalg.norm(correction), task_module.ASSEMBLY_MAX_STEP_MM)
        self.assertLess(correction[0], 0)
        self.assertGreater(correction[1], 0)
        np.testing.assert_allclose(aligned_tcp[2:], initial_tcp[2:])
        np.testing.assert_allclose(assembly_tcp[:3], aligned_tcp[:3] + offset)
        np.testing.assert_allclose(assembly_tcp[3:], aligned_tcp[3:])
        self.assertEqual(fake_sdk.cr_TcpToFlangePose.call_count, 2)
        self.assertEqual(self.detect.call_count, 4)
        task_module.ibvs.init_camera.assert_called_once_with(cam_index=2)
        self.assertEqual(
            [call.kwargs.get("prefix", "IMG") for call in self.capture.call_args_list],
            ["IMG", "IMG", "ALIGN", "OFFSET"],
        )
        self.assert_resources_released()

    def test_visual_telemetry_records_raw_and_limited_commands_and_actual_feedback(self):
        import tempfile
        from servo_telemetry import RunTelemetry
        from plot_servo_run import load_run

        with tempfile.TemporaryDirectory() as root:
            recorder = RunTelemetry(root)
            self.task.telemetry = recorder
            self.detect.side_effect = [(1820, 1180, 0.9), (1920, 1080, 0.9), None, None]
            self.assertTrue(self.task.move_to_assembly_position([12, -7, -20]))
            recorder.close("reported_success")
            rows = load_run(recorder.directory).rows

        control = next(row for row in rows if row["event"] == "control")
        self.assertAlmostEqual(control["requested_dx_mm"], -10 * task_module.ASSEMBLY_SERVO_GAIN)
        self.assertAlmostEqual(control["requested_dy_mm"], 10 * task_module.ASSEMBLY_SERVO_GAIN)
        self.assertAlmostEqual(np.hypot(control["dx_mm"], control["dy_mm"]),
                               task_module.ASSEMBLY_MAX_STEP_MM)
        self.assertEqual(control["step_limited"], 1)
        observations = [row for row in rows if row["event"] == "vision"]
        self.assertEqual([row["iteration"] for row in observations], [1, 2])
        feedback = [row for row in rows if row["event"] == "feedback"]
        self.assertGreater(len(feedback), 0)
        self.assertAlmostEqual(feedback[-1]["tcp_x_mm"], self.tcp[0])
        self.assertEqual(len(self.motion_targets), 2)

    def test_broken_telemetry_does_not_change_visual_motion_result(self):
        self.task.telemetry = Mock()
        self.task.telemetry.record.side_effect = OSError("disk unavailable")
        self.task.telemetry.set_phase.side_effect = OSError("disk unavailable")
        self.assertTrue(self.task.move_to_assembly_position([1, 2, 3]))
        np.testing.assert_allclose(self.motion_targets[0][:3], [101, 202, 303])

    def test_detection_failure_is_recorded_without_fabricating_error_measurements(self):
        import tempfile
        from servo_telemetry import RunTelemetry
        from plot_servo_run import load_run

        with tempfile.TemporaryDirectory() as root:
            recorder = RunTelemetry(root)
            self.task.telemetry = recorder
            self.detect.return_value = None
            self.assertFalse(self.task.move_to_assembly_position([1, 2, 3]))
            recorder.close("failed")
            rows = load_run(recorder.directory).rows
        failures = [row for row in rows if row["event"] == "detection_failed"]
        self.assertEqual(len(failures), 3)
        self.assertTrue(all(np.isnan(row["error_norm_px"]) for row in failures))
        self.assertFalse(any(row["event"] == "control" for row in rows))

    def test_standalone_servo_uses_the_same_bounded_fixed_gain_controller(self):
        import tempfile
        from servo_telemetry import RunTelemetry
        from plot_servo_run import load_run

        robot = task_module.ibvs.RobotController.__new__(task_module.ibvs.RobotController)
        robot.robotHandle = 123
        self._patch(task_module.ibvs, "SERVO_GAIN", 0.03)
        self._patch(task_module.ibvs, "J", np.diag([-1.0, 1.0]))
        self._patch(robot, "get_current_tcp_pose", side_effect=lambda: list(self.tcp))
        self._patch(robot, "get_current_joints", side_effect=lambda: list(self.joints))
        move = self._patch(robot, "move_to_joint")
        self.detect.side_effect = [(2020, 980, 0.9), (1920, 1080, 0.9)]
        with tempfile.TemporaryDirectory() as root:
            recorder = RunTelemetry(root)
            robot.telemetry = recorder
            task_module.ibvs.servo_align(robot, self.tcp_offset)
            recorder.close("reported_success")
            rows = load_run(recorder.directory).rows
        control = next(row for row in rows if row["event"] == "control")
        self.assertAlmostEqual(control["requested_dx_mm"], 3.0)
        self.assertAlmostEqual(control["requested_dy_mm"], 3.0)
        self.assertAlmostEqual(np.hypot(control["dx_mm"], control["dy_mm"]), 1)
        self.assertEqual(control["step_limited"], 1)
        self.assertEqual(control["effective_gain"], 0.03)
        move.assert_called_once()

    def test_adaptive_gain_and_step_ceiling_are_recorded_from_actual_control_decisions(self):
        import tempfile
        from servo_telemetry import RunTelemetry
        from plot_servo_run import load_run

        self._patch(task_module.ibvs, "SERVO_MODE", "adaptive")
        self._patch(task_module.ibvs, "SERVO_GAIN", 0.03)
        self.detect.side_effect = [(1935, 1080, 0.9), (1925, 1080, 0.9), (1920, 1080, 0.9), None, None]
        with tempfile.TemporaryDirectory() as root:
            recorder = RunTelemetry(root)
            self.task.telemetry = recorder
            self.assertTrue(self.task.move_to_assembly_position([1, 2, 3]))
            recorder.close("reported_success")
            controls = [r for r in load_run(recorder.directory).rows if r["event"] == "control"]
        self.assertEqual(len(controls), 2)
        self.assertGreater(controls[0]["effective_gain"], controls[1]["effective_gain"])
        self.assertGreater(controls[0]["step_limit_mm"], controls[1]["step_limit_mm"])
        for control in controls:
            self.assertLessEqual(control["selected_step_mm"], control["step_limit_mm"] + 1e-12)
            self.assertLessEqual(control["step_limit_mm"], task_module.ASSEMBLY_MAX_STEP_MM)

    def test_invalid_adaptive_configuration_does_not_change_mode_or_issue_motion(self):
        self._patch(task_module.ibvs, "ADAPTIVE_MAX_GAIN", 0.001)
        with self.assertRaises(ValueError):
            task_module.ibvs.configure_servo("adaptive")
        self.assertEqual(task_module.ibvs.SERVO_MODE, "fixed")
        self._patch(task_module, "ASSEMBLY_SERVO_MAX_GAIN", 0.001)
        self.assertFalse(self.task.move_to_assembly_position([1, 2, 3]))
        fake_sdk.cr_move_joint.assert_not_called()

    def test_snapshot_protocol_errors_do_not_change_completed_visual_motion(self):
        self.detect.side_effect = [
            (1920.0, 1080.0, 0.9),
            task_module.ibvs.DetectionAPIError("ALIGN snapshot unavailable"),
            task_module.ibvs.DetectionAPIError("OFFSET snapshot unavailable"),
        ]
        self.assertTrue(self.task.move_to_assembly_position([1, 2, 3]))
        np.testing.assert_allclose(self.motion_targets[0][:3], [101, 202, 303])
        self.assert_resources_released()

    def test_circle_fine_stage_moves_before_offset_and_offset_uses_refined_tcp(self):
        from test_circle_center_servo import hole
        self._patch(task_module.ibvs, "FINE_ENABLED", True)
        initial = np.asarray(self.tcp).copy()
        # A 4.25 px fitted-centre error triggers correction under the entry's
        # independent 4 px fine threshold after box-centre handoff.
        with patch("circle_center_servo.CircleRefinementClient.measure", side_effect=[
            hole(center=(1924.25, 1080.)), hole(), hole(), hole()
        ]) as measure:
            self.assertTrue(self.task.move_to_assembly_position([12., -7., 0.]))
        self.assertEqual(measure.call_count, 4)
        self.assertEqual(len(self.motion_targets), 2)
        fine_tcp, assembly_tcp = np.asarray(self.motion_targets)
        self.assertGreater(np.linalg.norm(fine_tcp[:2]-initial[:2]), 0)
        self.assertLessEqual(np.linalg.norm(fine_tcp[:2]-initial[:2]), .15)
        np.testing.assert_allclose(fine_tcp[2:], initial[2:])
        np.testing.assert_allclose(assembly_tcp[:3], fine_tcp[:3]+[12., -7., 0.])
        self.assertEqual([call.kwargs.get("prefix", "IMG") for call in self.capture.call_args_list],
                         ["IMG", "FINE", "FINE", "FINE", "FINE", "ALIGN", "OFFSET"])
        self.assert_resources_released()

    def test_adaptive_coarse_and_dev_fine_share_telemetry_without_changing_fine_tuning(self):
        import tempfile
        from test_circle_center_servo import hole
        from circle_center_servo import CircleMeasurementError
        from servo_telemetry import RunTelemetry
        from plot_servo_run import load_run, summarize

        self._patch(task_module.ibvs, "FINE_ENABLED", True)
        self._patch(task_module.ibvs, "SERVO_MODE", "adaptive")
        self._patch(task_module.ibvs, "SERVO_GAIN", .03)
        self.detect.side_effect = [(1935., 1080., .9), (1920., 1080., .9), None, None]
        config = task_module.ibvs.configure_servo()
        with tempfile.TemporaryDirectory() as root:
            recorder = RunTelemetry(root, config={"align_tol_px": 2., **config})
            self.task.telemetry = recorder
            with patch.object(task_module.ibvs.CircleRefinementClient, "measure", side_effect=[
                CircleMeasurementError("review"), hole(center=(1924.25, 1080.)), hole(), hole(), hole()
            ]):
                self.assertTrue(self.task.move_to_assembly_position([12., -7., 0.]))
            recorder.close("reported_success")
            run = load_run(recorder.directory)
        controls = [r for r in run.rows if r["event"] == "control"]
        self.assertEqual([r["phase"] for r in controls], ["servo_align", "circle_fine"])
        self.assertGreater(controls[0]["effective_gain"], .03)
        self.assertAlmostEqual(controls[1]["effective_gain"], .45 + (.70 - .45) * .25 / 6)
        self.assertEqual(controls[1]["step_limit_mm"], .50)
        self.assertLessEqual(controls[1]["selected_step_mm"], .50)
        observations = [r for r in run.rows if r["event"] in ("vision", "detection_failed")]
        self.assertEqual([r["iteration"] for r in observations], list(range(1, 8)))
        summary = summarize(run)
        self.assertTrue(summary["alignment_reached"])
        self.assertEqual(summary["threshold_px"], 4.0)
        self.assertEqual(summary["stable_alignment_step"], 7)
        from matplotlib import pyplot as plt
        from plot_panels import draw_single
        figure = plt.figure()
        try:
            draw_single(figure, run, "servo_convergence")
            threshold = next(line for line in figure.axes[0].lines
                             if line.get_label() == "Phase threshold")
            np.testing.assert_allclose(threshold.get_ydata(), [2., 2., 4., 4., 4., 4., 4.])
        finally:
            plt.close(figure)
        # A coarse threshold observation cannot masquerade as fine convergence.
        run.rows = [r for r in run.rows if r["phase"] != "circle_fine"]
        self.assertFalse(summarize(run)["alignment_reached"])

    def test_combined_cli_validates_and_records_both_stage_settings_before_callback(self):
        import tempfile
        from servo_telemetry import run_visualized
        self._patch(task_module.ibvs, "FINE_ENABLED", True)
        self._patch(task_module.ibvs, "SERVO_MODE", "adaptive")
        self._patch(task_module.ibvs, "CIRCLE_REFINE_URL", None)
        self._patch(task_module.ibvs, "CIRCLE_PLOTS_ENABLED", True)
        records = []
        with tempfile.TemporaryDirectory() as root, patch("servo_telemetry.RunTelemetry.launch_viewer"):
            result = run_visualized(
                lambda telemetry: records.append(telemetry.metadata["config"]) or 0, {},
                argv=["--servo-mode", "fixed", "--alignment-mode", "coarse-only",
                      "--no-live-plots", "--no-circle-plots", "--output-dir", root],
                configure_controller=task_module.ibvs.configure_servo,
                add_arguments=lambda parser: task_module.ibvs.configure_alignment(parser=parser),
                configure_run=task_module.ibvs.configure_alignment)
        self.assertEqual(result, 0)
        self.assertEqual(records[0]["servo_mode"], "fixed")
        self.assertFalse(records[0]["fine_enabled"])
        self.assertEqual(records[0]["fine_settings"]["gain"], .45)
        self.assertFalse(task_module.ibvs.CIRCLE_PLOTS_ENABLED)

    def test_fine_assembly_waiter_allows_point_eight_mm_z_error(self):
        from test_circle_center_servo import hole
        self._patch(task_module.ibvs, "FINE_ENABLED", True)
        original_move = self._move_joint
        def move_with_z_error(*args):
            result = original_move(*args)
            if len(self.motion_targets) == 1:
                self.tcp[2] -= .8
            return result
        fake_sdk.cr_move_joint.side_effect = move_with_z_error
        with patch.object(task_module.ibvs.CircleRefinementClient, "measure", side_effect=[
                hole(center=(1930., 1080.)), hole(), hole(), hole()]):
            self.assertTrue(self.task.move_to_assembly_position([1., 2., 0.]))
        self.assertEqual(len(self.motion_targets), 2)  # Fine correction and then offset.
        self.assertAlmostEqual(self.tcp[2], 299.2)

    def test_failed_circle_stage_blocks_offset_and_cleans_up(self):
        from circle_center_servo import CircleMeasurementError, CircleProtocolError
        self._patch(task_module.ibvs, "FINE_ENABLED", True)
        for error in (CircleMeasurementError("review"), CircleProtocolError("HTTP 404")):
            with self.subTest(error=error), patch("circle_center_servo.CircleRefinementClient.measure",
                                                 side_effect=error) as measure:
                self.assertFalse(self.task.move_to_assembly_position([12., -7., 0.]))
                self.assertEqual(measure.call_count, 3 if isinstance(error, CircleMeasurementError) else 1)
                self.assertEqual(self.motion_targets, [])
                self.assertIsNone(task_module.ibvs.cap)

    def test_fine_estimated_jacobian_converges_independently_of_coarse_matrix(self):
        from test_circle_center_servo import hole
        self._patch(task_module.ibvs, "J", np.zeros((2, 2)))
        events = self._patch(task_module.ibvs, "record_alignment")
        # Retain the old plant response to exercise mismatch with the updated estimate.
        matrix = np.array([[-18.47, 1.52], [.80, 21.19]])
        origin = np.asarray(self.tcp).copy()
        start_center = np.array([1914.16, 1074.72])
        for scale in (.8, 1., 1.2):
            with self.subTest(actual_response_scale=scale):
                pose = origin.copy()
                moves = []
                robot = Mock()
                robot.get_current_tcp_pose.side_effect = lambda: pose.copy()

                def measure(image_path, hint):
                    center = start_center + scale * matrix @ (pose[:2] - origin[:2])
                    return hole(center=center, detection=center)

                def move(destination):
                    delta = np.asarray(destination)[:2] - pose[:2]
                    self.assertLessEqual(np.linalg.norm(delta), task_module.ibvs.FINE_SETTINGS.max_step_mm + 1e-6)
                    pose[:2] += .85 * delta  # Imperfect actual motion feedback.
                    moves.append(pose.copy())

                with patch.object(task_module.ibvs.CircleRefinementClient, "measure", side_effect=measure):
                    result = task_module.ibvs.fine_align(robot, self.tcp_offset,
                                                       (*start_center, .95), move=move)
                final_center = start_center + scale * matrix @ (np.asarray(result[:2]) - origin[:2])
                self.assertLess(np.linalg.norm(final_center - [1920., 1080.]), 4.0)
                self.assertGreaterEqual(len(moves), 1)
                np.testing.assert_array_equal(result[2:], origin[2:])
        starts = [call.kwargs for call in events.call_args_list if call.args[0] == "fine_start"]
        self.assertEqual(len(starts), 3)
        for start in starts:
            np.testing.assert_array_equal(start["jacobian"], task_module.ibvs.FINE_J)

    def test_standalone_alignment_enters_same_fine_loop_after_coarse_convergence(self):
        self._patch(task_module.ibvs, "FINE_ENABLED", True)
        robot = Mock()
        refined = [99., 201., *self.tcp[2:]]
        with patch.object(task_module.ibvs, "fine_align", return_value=refined) as fine:
            result = task_module.ibvs.servo_align(robot, self.tcp_offset)
        self.assertEqual(result, refined)
        fine.assert_called_once_with(robot, self.tcp_offset, (1920., 1080., .9))
        robot.move_to_joint.assert_not_called()

    def test_alignment_wrapper_starts_background_plots_before_returning(self):
        self._patch(task_module.ibvs, "VISUALIZATION_ENABLED", True)
        self._patch(task_module.ibvs, "CIRCLE_PLOTS_ENABLED", True)
        self._patch(task_module.ibvs, "_alignment_run", None)
        with patch("circle_visualization.CircleRun") as run_class:
            result = task_module.ibvs.visualize_alignment(lambda: self.tcp.copy())()
            self.assertEqual(result, self.tcp)
            run_class.return_value.finish.assert_called_once_with(plots=True, background=True)
        self.assertIsNone(task_module.ibvs._alignment_run)

    def test_alignment_options_default_to_two_stages_and_reject_other_model(self):
        self._patch(task_module.ibvs, "CIRCLE_REFINE_URL", None)
        task_module.ibvs.configure_alignment([])
        self.assertTrue(task_module.ibvs.FINE_ENABLED)
        task_module.ibvs.configure_alignment(["--alignment-mode", "coarse-only"])
        self.assertFalse(task_module.ibvs.FINE_ENABLED)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            task_module.ibvs.configure_alignment(["--circle-refine-url", "http://localhost/api/usb_hole7_circle_refine"])

    def test_standalone_sdk_feedback_error_cannot_be_used_as_tcp(self):
        controller = task_module.ibvs.RobotController.__new__(task_module.ibvs.RobotController)
        controller.robotHandle = 123
        with patch.object(task_module.ibvs.cgxiapi, "cr_get_tcpActualPose", create=True,
                          return_value=basestruct.CRresult(basestruct.CRresult.para_error)):
            with self.assertRaisesRegex(RuntimeError, "读取实际 TCP"):
                controller.get_current_tcp_pose()

    def test_default_offset_comes_from_ibvs_configuration(self):
        self._patch(task_module.ibvs, "OFFSET_X", 5.0)
        self._patch(task_module.ibvs, "OFFSET_Y", -6.0)
        self._patch(task_module.ibvs, "OFFSET_Z", -7.0)
        initial_tcp = np.array(self.tcp)
        self.assertTrue(self.task.move_to_assembly_position())
        self.assertEqual(len(self.motion_targets), 1)
        np.testing.assert_allclose(self.motion_targets[0][:3], initial_tcp[:3] + [5, -6, -7])
        self.assert_resources_released()

    def test_lost_target_aborts_without_offset_motion(self):
        self.detect.return_value = None
        self.assertFalse(self.task.move_to_assembly_position([10, 20, 30]))
        self.assertEqual(self.detect.call_count, 3)
        fake_sdk.cr_move_joint.assert_not_called()
        self.assert_resources_released()

    def test_api_validation_error_aborts_immediately_without_motion(self):
        self.detect.side_effect = task_module.ibvs.DetectionAPIError(
            'HTTP 422: {"detail":[{"loc":["body","file"],"msg":"Field required"}]}'
        )
        self.assertFalse(self.task.move_to_assembly_position([10, 20, 30]))
        self.detect.assert_called_once()
        self.capture.assert_called_once()
        fake_sdk.cr_move_joint.assert_not_called()
        self.assert_resources_released()

    def test_visual_alignment_reuses_preview_without_reopening_or_releasing_camera(self):
        preview = Mock(camera_index=0)
        preview.isOpened.return_value = True
        self.task.camera_preview = preview
        self.assertTrue(self.task.move_to_assembly_position())
        task_module.ibvs.init_camera.assert_not_called()
        preview.release.assert_not_called()
        self.assertIsNone(task_module.ibvs.cap)

    def test_preview_is_kept_running_after_detection_failure(self):
        preview = Mock(camera_index=0)
        preview.isOpened.return_value = True
        self.task.camera_preview = preview
        self.detect.return_value = None
        self.assertFalse(self.task.move_to_assembly_position())
        preview.release.assert_not_called()
        self.assertIsNone(task_module.ibvs.cap)
        fake_sdk.cr_move_joint.assert_not_called()

    def test_failed_shared_camera_prevents_visual_motion(self):
        preview = Mock(camera_index=0)
        preview.isOpened.return_value = False
        self.task.camera_preview = preview
        self.assertFalse(self.task.move_to_assembly_position())
        task_module.ibvs.init_camera.assert_not_called()
        self.capture.assert_not_called()
        fake_sdk.cr_move_joint.assert_not_called()

    def test_main_keeps_preview_active_during_task_and_releases_it_afterwards(self):
        preview = Mock()
        preview.start.return_value = True
        esd = Mock()
        events = []
        with patch.object(task_module, "CameraPreview", return_value=preview), \
                patch.object(task_module, "connect_robot", return_value=123), \
                patch.object(task_module, "connect_esd", return_value=esd), \
                patch.object(task_module, "disconnect_robot"), \
                patch.object(task_module, "disconnect_esd"), \
                patch.object(task_module, "RobotESDPickAssemblyTask") as task_class:
            preview.start.side_effect = lambda: events.append("start") or True
            task_class.return_value.execute_ring_task.side_effect = lambda **kwargs: events.append("task") or True
            preview.release.side_effect = lambda: events.append("release")
            self.assertEqual(task_module.main(), 0)
        self.assertEqual(events, ["start", "task", "release"])
        task_class.assert_called_once_with(123, esd, camera_preview=preview)

    def test_main_does_not_connect_robot_when_camera_start_fails(self):
        preview = Mock()
        preview.start.return_value = False
        with patch.object(task_module, "CameraPreview", return_value=preview), \
                patch.object(task_module, "connect_robot") as connect, \
                patch.object(task_module, "disconnect_robot"), \
                patch.object(task_module, "disconnect_esd"):
            self.assertEqual(task_module.main(), -1)
        connect.assert_not_called()
        preview.release.assert_called_once()

    def test_iteration_limit_aborts_before_offset(self):
        self._patch(task_module, "ASSEMBLY_MAX_SERVO_ITERATIONS", 8)
        self.detect.return_value = (1820.0, 1180.0, 0.9)
        self.assertFalse(self.task.move_to_assembly_position([10, 20, 30]))
        self.assertEqual(len(self.motion_targets), 8)
        self.assert_resources_released()

    def test_wrong_resolution_aborts_before_motion(self):
        self.imread.return_value = types.SimpleNamespace(shape=(1080, 1920, 3))
        self.assertFalse(self.task.move_to_assembly_position())
        fake_sdk.cr_move_joint.assert_not_called()
        self.assert_resources_released()

    def test_motion_failure_prevents_offset_motion(self):
        self.detect.return_value = (1820.0, 1180.0, 0.9)
        self.motion_code = basestruct.CRresult.move_error
        self.assertFalse(self.task.move_to_assembly_position([10, 20, 30]))
        self.assertEqual(len(self.motion_targets), 1)
        self.assert_resources_released()

    def test_inverse_failure_prevents_motion(self):
        self.ik_code = basestruct.CRresult.para_error
        self.assertFalse(self.task.move_to_assembly_position())
        fake_sdk.cr_move_joint.assert_not_called()
        self.assert_resources_released()

    def test_motion_returning_success_but_not_arriving_fails(self):
        self.update_feedback = False
        self._patch(task_module.time, "monotonic", side_effect=[0.0, 0.0, 11.0])
        self.assertFalse(self.task.move_to_assembly_position([10, 20, 30]))
        self.assertEqual(len(self.motion_targets), 1)
        self.assert_resources_released()

    def test_invalid_robot_mode_aborts_before_opening_camera(self):
        self.robot_mode = basestruct.RobotModes.ProtectiveStop
        self.assertFalse(self.task.move_to_assembly_position())
        task_module.ibvs.init_camera.assert_not_called()
        fake_sdk.cr_move_joint.assert_not_called()

    def test_singular_jacobian_aborts_without_motion(self):
        self._patch(task_module.ibvs, "J", np.zeros((2, 2)))
        self.assertFalse(self.task.move_to_assembly_position())
        fake_sdk.cr_move_joint.assert_not_called()
        self.assert_resources_released()

    def test_explicit_tcp_move_uses_tcp_conversion_and_inverse_kinematics(self):
        target = [498.73, -816.88, 140.89, 90.0, -88.51, 90.0]
        self.assertTrue(self.task.move_to_tcp_pose(target, speed=35, acc=25))
        np.testing.assert_allclose(self.motion_targets, [target])
        fake_sdk.cr_TcpToFlangePose.assert_called_once()
        conversion = fake_sdk.cr_TcpToFlangePose.call_args.args
        self.assertEqual(conversion[0], target)
        self.assertEqual(conversion[1], self.tcp_offset)
        np.testing.assert_allclose(
            fake_sdk.cr_kineInverse.call_args.args[1],
            np.array(target) - self.tcp_offset,
        )
        parameters = fake_sdk.cr_move_joint.call_args.args[1]
        self.assertEqual(list(parameters.speed), [35.0] * 6)
        self.assertEqual(list(parameters.acc), [25.0] * 6)
        task_module.ibvs.init_camera.assert_not_called()
        fake_sdk.cr_create_robot.assert_not_called()
        fake_sdk.cr_destroy_robot.assert_not_called()

    def test_explicit_tcp_inverse_failure_prevents_motion(self):
        self.ik_code = basestruct.CRresult.para_error
        self.assertFalse(self.task.move_to_tcp_pose(task_module.SCREW_HOLE_TCP_REFERENCE_POSE))
        fake_sdk.cr_move_joint.assert_not_called()
        task_module.ibvs.init_camera.assert_not_called()

    def test_taught_anchor_uses_exact_joint_target_without_inverse_kinematics(self):
        target = [107.88, 53.64, 82.78, 222.37, -17.31, -269.35]
        # 即使旧笛卡尔目标不可逆解或不等于实际 TCP，也应依据示教关节到位。
        self.ik_code = basestruct.CRresult.para_error
        self.assertTrue(self.task.move_to_screw_hole_above(target, speed=35, acc=25))
        parameters = fake_sdk.cr_move_joint.call_args.args[1]
        self.assertEqual(list(parameters.jointpos), target)
        self.assertEqual(list(parameters.speed), [35.0] * 6)
        self.assertEqual(list(parameters.acc), [25.0] * 6)
        fake_sdk.cr_kineInverse.assert_not_called()
        fake_sdk.cr_TcpToFlangePose.assert_not_called()
        fake_sdk.cr_kineForward.assert_called_once()
        task_module.ibvs.init_camera.assert_not_called()
        diagnostics = self.task.screw_hole_diagnostics
        self.assertEqual(diagnostics["target_joints_deg"], target)
        self.assertEqual(diagnostics["actual_joints_deg"], target)
        self.assertEqual(diagnostics["actual_tcp_pose"], self.joint_motion_tcp)
        self.assertEqual(diagnostics["tcp_name"], "assembly_tool")
        self.assertEqual(diagnostics["tcp_offset"], self.tcp_offset)
        np.testing.assert_allclose(
            diagnostics["tcp_xyz_minus_reference_mm"],
            np.array(self.joint_motion_tcp[:3]) - task_module.SCREW_HOLE_TCP_REFERENCE_POSE[:3],
        )
        np.testing.assert_allclose(
            diagnostics["flange_pose_from_fk"], np.array(self.joint_motion_tcp) - self.tcp_offset
        )
        fake_sdk.cr_create_robot.assert_not_called()
        fake_sdk.cr_destroy_robot.assert_not_called()

    def test_taught_anchor_motion_failure_does_not_report_arrival(self):
        self.motion_code = basestruct.CRresult.move_error
        self.assertFalse(self.task.move_to_screw_hole_above())
        self.assertIsNone(self.task.screw_hole_diagnostics)
        fake_sdk.cr_kineForward.assert_not_called()
        fake_sdk.cr_kineInverse.assert_not_called()

    def test_taught_anchor_success_response_without_joint_arrival_is_failure(self):
        self.update_feedback = False
        self._patch(task_module.time, "monotonic", side_effect=[0.0, 0.0, 11.0])
        self.assertFalse(self.task.move_to_screw_hole_above())
        self.assertIsNone(self.task.screw_hole_diagnostics)
        fake_sdk.cr_kineForward.assert_not_called()

    def test_taught_anchor_can_disable_cartesian_reference_comparison(self):
        self.assertTrue(self.task.move_to_screw_hole_above(tcp_reference=None))
        diagnostics = self.task.screw_hole_diagnostics
        self.assertIsNone(diagnostics["reference_tcp_pose"])
        self.assertNotIn("tcp_xyz_minus_reference_mm", diagnostics)

    def test_forward_kinematics_diagnostic_failure_does_not_change_taught_motion(self):
        fake_sdk.cr_kineForward.side_effect = None
        fake_sdk.cr_kineForward.return_value = basestruct.CRresult.para_error
        self.assertTrue(self.task.move_to_screw_hole_above())
        diagnostics = self.task.screw_hole_diagnostics
        self.assertIn("fk_diagnostic_error", diagnostics)
        self.assertNotIn("flange_pose_from_fk", diagnostics)
        self.assertEqual(diagnostics["actual_tcp_pose"], self.joint_motion_tcp)
        self.assertEqual(fake_sdk.cr_move_joint.call_count, 1)

    def test_invalid_taught_joint_configuration_is_rejected_before_motion(self):
        self.assertFalse(self.task.move_to_screw_hole_above([1, 2, 3]))
        fake_sdk.cr_move_joint.assert_not_called()
        fake_sdk.cr_get_robotStateData.assert_not_called()

    def test_pickup_spin_uses_forward_commands_for_two_seconds_without_downward_motion(self):
        self.task.esd.isConnected.return_value = True
        self.task.esd.startTightening.return_value = True
        self.task.esd.stopTightening.return_value = True

        with patch.object(task_module.cgxiapi, "cr_set_configDigitalOut", create=True) as digital_out:
            self.assertTrue(self.task.spin_screwdriver_after_pickup())
            digital_out.assert_not_called()  # 包括控制下压的 DO2 在内，不改动任何数字输出。

        self.task.esd.startTightening.assert_called_once()
        self.task.esd.stopTightening.assert_called_once()
        task_module.time.sleep.assert_called_once_with(2.0)
        fake_sdk.cr_move_joint.assert_not_called()
        fake_sdk.cr_move_line.assert_not_called()

    def test_pickup_spin_stops_before_return_nodes_and_only_after_pickup(self):
        events = []
        self._patch(
            self.task, "move_to_joint_pose",
            side_effect=lambda joints, *args, **kwargs: events.append(("joint", tuple(joints))) or True,
        )
        self._patch(self.task, "pickup_screw", side_effect=lambda: events.append(("pickup",)) or True)
        self._patch(task_module.time, "sleep", side_effect=lambda seconds: events.append(("sleep", seconds)))
        start = self._patch(self.task, "start_tightening", side_effect=lambda: events.append(("start",)) or True)
        stop = self._patch(self.task, "stop_tightening", side_effect=lambda: events.append(("stop",)) or True)
        self._patch(self.task, "move_to_screw_hole_above", return_value=False)
        self.task.esd.isConnected.return_value = True

        self.assertFalse(self.task.execute_task())  # 在螺孔定位前结束模拟。

        approach = ("joint", task_module.APPROACH_PICKUP_JOINT_ANGLES)
        return_index = events.index(approach, events.index(("pickup",)) + 1)
        self.assertEqual(events[return_index + 1:return_index + 5], [
            ("sleep", 0.5), ("start",), ("sleep", 2.0), ("stop",),
        ])
        self.assertEqual([event for event in events[return_index + 5:] if event[0] == "joint"], [
            *(("joint", joints) for joints in reversed(task_module.INTERMEDIATE_JOINT_ANGLES)),
            ("joint", task_module.PHOTO_JOINT_ANGLES),
        ])
        self.assertLess(events.index(("pickup",)), events.index(("start",)))
        start.assert_called_once()
        stop.assert_called_once()

    def _prepare_pickup_spin_failure(self):
        waypoints = self._patch(self.task, "_move_joint_waypoints", return_value=True)
        self._patch(self.task, "move_to_joint_pose", return_value=True)
        self._patch(self.task, "pickup_screw", return_value=True)
        above = self._patch(self.task, "move_to_screw_hole_above", return_value=False)
        start = self._patch(self.task, "start_tightening", return_value=True)
        stop = self._patch(self.task, "stop_tightening", return_value=True)
        self.task.esd.isConnected.return_value = True
        return waypoints, above, start, stop

    def test_pickup_spin_failure_prevents_return_motion(self):
        for failure in ("disconnected", "start", "stop"):
            with self.subTest(failure=failure):
                waypoints, above, start, stop = self._prepare_pickup_spin_failure()
                if failure == "disconnected":
                    self.task.esd.isConnected.return_value = False
                elif failure == "start":
                    start.return_value = False
                else:
                    stop.return_value = False

                self.assertFalse(self.task.execute_task())

                self.assertEqual(waypoints.call_count, 1)  # 只执行去程，不开始回程。
                above.assert_not_called()
                if failure == "disconnected":
                    start.assert_not_called()
                    stop.assert_not_called()
                else:
                    stop.assert_called_once()

    def test_pickup_spin_exception_or_interrupt_stops_before_return_motion(self):
        for error in (RuntimeError("旋转等待异常"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                waypoints, above, start, stop = self._prepare_pickup_spin_failure()

                def interrupt_spin(seconds):
                    if start.called and not stop.called:
                        raise error

                task_module.time.sleep.side_effect = interrupt_spin
                with self.assertRaises(type(error)):
                    self.task.execute_task()

                stop.assert_called_once()
                self.assertEqual(waypoints.call_count, 1)
                above.assert_not_called()

    def _prepare_timed_tightening(self):
        # 跳过运动和 IO，只验证拧紧阶段的时序及失败处理。
        for method in ("_move_joint_waypoints", "move_to_joint_pose", "pickup_screw",
                       "move_to_screw_hole_above", "move_to_assembly_position",
                       "move_to_assembly_z", "push_esd", "place_screw", "spin_screwdriver_after_pickup"):
            self._patch(self.task, method, return_value=True)
        self.task.esd.isConnected.return_value = True
        events = []
        self._patch(task_module.time, "sleep", side_effect=lambda seconds: events.append(("sleep", seconds)))
        start = self._patch(
            self.task, "start_tightening", side_effect=lambda: events.append(("start",)) or True
        )
        stop = self._patch(
            self.task, "stop_tightening", side_effect=lambda: events.append(("stop",)) or True
        )
        release = self._patch(self.task, "release_esd", return_value=True)
        return events, start, stop, release

    def test_tightening_default_wait_is_three_point_three_seconds(self):
        events, start, stop, release = self._prepare_timed_tightening()
        self.assertTrue(self.task.execute_task())
        waits = events[events.index(("start",)) + 1:events.index(("stop",))]
        self.assertEqual(len(waits), 4)
        self.assertEqual(waits[:3], [("sleep", 1.0)] * 3)
        self.assertAlmostEqual(waits[3][1], 0.5)
        self.assertAlmostEqual(sum(seconds for _, seconds in waits), 3.5)
        start.assert_called_once()
        stop.assert_called_once()
        release.assert_called_once()

    def test_tightening_duration_supports_fractional_seconds(self):
        events, _, stop, _ = self._prepare_timed_tightening()
        self.assertTrue(self.task.execute_task(tightening_duration_s=1.5))
        waits = events[events.index(("start",)) + 1:events.index(("stop",))]
        self.assertEqual(waits, [("sleep", 1.0), ("sleep", 0.5)])
        stop.assert_called_once()

    def test_tightening_invalid_duration_is_rejected_before_motion(self):
        _, start, stop, _ = self._prepare_timed_tightening()
        for duration in (0, -1, float("nan"), float("inf"), "invalid", None):
            with self.subTest(duration=duration):
                self.assertFalse(self.task.execute_task(tightening_duration_s=duration))
        self.task._move_joint_waypoints.assert_not_called()
        start.assert_not_called()
        stop.assert_not_called()

    def test_tightening_exception_or_keyboard_interrupt_still_stops(self):
        for error in (RuntimeError("等待异常"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                _, start, stop, release = self._prepare_timed_tightening()

                def interrupt_during_tightening(seconds):
                    if start.called and not stop.called:
                        raise error

                task_module.time.sleep.side_effect = interrupt_during_tightening
                with self.assertRaises(type(error)):
                    self.task.execute_task()
                stop.assert_called_once()
                release.assert_not_called()

    def test_tightening_stop_failure_aborts_before_release(self):
        _, _, stop, release = self._prepare_timed_tightening()
        stop.side_effect = None
        stop.return_value = False
        self.assertFalse(self.task.execute_task())
        stop.assert_called_once()
        release.assert_not_called()

    def test_tightening_start_failure_still_attempts_stop(self):
        _, start, stop, release = self._prepare_timed_tightening()
        start.side_effect = None
        start.return_value = False
        self.assertFalse(self.task.execute_task())
        stop.assert_called_once()
        release.assert_not_called()

    def test_tightening_disconnected_screwdriver_does_not_start(self):
        _, start, stop, release = self._prepare_timed_tightening()
        self.task.esd.isConnected.return_value = False
        self.assertFalse(self.task.execute_task())
        start.assert_not_called()
        stop.assert_not_called()
        release.assert_not_called()

    def test_complete_route_and_pickup_wait_precede_unchanged_assembly(self):
        events = []

        def joint_move(joints, speed, acc):
            events.append(("joint", tuple(joints)))
            return True

        move = self._patch(self.task, "move_to_joint_pose", side_effect=joint_move)
        self._patch(task_module.time, "sleep", side_effect=lambda duration: events.append(("sleep", duration)))
        for method in ("pickup_screw", "push_esd", "place_screw", "start_tightening",
                       "stop_tightening", "release_esd"):
            self._patch(self.task, method, side_effect=lambda name=method: events.append((name,)) or True)
        self._patch(
            self.task, "spin_screwdriver_after_pickup",
            side_effect=lambda: events.append(("pickup_spin",)) or True,
        )
        above = self._patch(
            self.task, "move_to_screw_hole_above",
            side_effect=lambda joints, speed, acc, tcp_reference:
                events.append(("above_joint", tuple(joints))) or True,
        )
        visual = self._patch(
            self.task, "move_to_assembly_position",
            side_effect=lambda offset, camera: events.append(("visual",)) or True,
        )
        z_move = self._patch(
            self.task, "move_to_assembly_z",
            side_effect=lambda: events.append(("assembly_z",)) or True,
        )
        self.task.esd.isConnected.return_value = True

        photo = (105.35, 58.13, 55.37, 245.25, -14.75, -270.83)
        node1 = (112.99, 53.66, 64.20, 241.52, -112.40, -271.39)
        node2 = (30.43, 19.08, 128.14, 211.92, -29.23, -271.21)
        node3 = (46.97, 20.82, 125.26, 213.35, -135.76, -271.38)
        approach = (-66.74, 12.33, 135.72, 211.04, -22.07, -271.14)
        pickup = (-66.75, 32.37, 136.93, 189.70, -22.08, -271.04)
        target = (107.88, 53.64, 82.78, 222.37, -17.31, -269.35)
        self.assertTrue(self.task.execute_task(
            approach_pickup_joint_angles=approach,
            pickup_joint_angles=pickup,
            photo_joint_angles=photo,
            intermediate_joint_angles=(node1, node2, node3),
            screw_hole_joint_angles=target,
            wait_after_pickup=2,
            motion_speed=50,
            motion_acc=50,
        ))
        self.assertEqual(
            [tuple(call.args[0]) for call in move.call_args_list],
            [photo, node1, node2, node3, approach, pickup,
             approach, node3, node2, node1, photo],
        )
        pickup_index = events.index(("pickup_screw",))
        self.assertEqual(events[pickup_index - 2], ("joint", pickup))
        self.assertEqual(events[pickup_index + 1], ("sleep", 2))
        self.assertEqual(events[pickup_index + 2], ("joint", approach))
        self.assertEqual(events[pickup_index + 3], ("sleep", 0.5))
        self.assertEqual(events[pickup_index + 4], ("pickup_spin",))
        self.assertEqual(events[pickup_index + 5], ("joint", node3))
        above.assert_called_once_with(
            target, 50, 50, tcp_reference=task_module.SCREW_HOLE_TCP_REFERENCE_POSE
        )
        visual.assert_called_once_with(None, 0)
        z_move.assert_called_once_with()
        visual_index = events.index(("visual",))
        self.assertEqual(events[visual_index + 1], ("assembly_z",))
        self.assertEqual(events[visual_index + 2], ("sleep", 15))
        self.assertEqual(events[visual_index + 3], ("push_esd",))
        operations = [event[0] for event in events if event[0] not in ("joint", "sleep")]
        self.assertEqual(operations, ["pickup_screw", "pickup_spin", "above_joint", "visual", "assembly_z", "push_esd",
                                     "place_screw", "start_tightening", "stop_tightening", "release_esd"])
        above_index = events.index(("above_joint", target))
        self.assertEqual(events[above_index - 2], ("joint", photo))

    def test_outbound_waypoint_failure_stops_before_pickup(self):
        move = self._patch(self.task, "move_to_joint_pose", side_effect=[True, True, False])
        pickup = self._patch(self.task, "pickup_screw", return_value=True)
        above = self._patch(self.task, "move_to_screw_hole_above", return_value=True)
        visual = self._patch(self.task, "move_to_assembly_position", return_value=True)
        self.assertFalse(self.task.execute_task())
        self.assertEqual(move.call_count, 3)
        pickup.assert_not_called()
        above.assert_not_called()
        visual.assert_not_called()

    def test_return_to_pickup_approach_failure_stops_before_return_nodes(self):
        move = self._patch(self.task, "move_to_joint_pose", side_effect=[True] * 6 + [False])
        self._patch(self.task, "pickup_screw", return_value=True)
        above = self._patch(self.task, "move_to_screw_hole_above", return_value=True)
        visual = self._patch(self.task, "move_to_assembly_position", return_value=True)
        self.assertFalse(self.task.execute_task())
        self.assertEqual(move.call_count, 7)
        above.assert_not_called()
        visual.assert_not_called()

    def test_return_waypoint_failure_stops_before_anchor_and_vision(self):
        move = self._patch(self.task, "move_to_joint_pose", side_effect=[True] * 8 + [False])
        self._patch(self.task, "pickup_screw", return_value=True)
        above = self._patch(self.task, "move_to_screw_hole_above", return_value=True)
        visual = self._patch(self.task, "move_to_assembly_position", return_value=True)
        self.assertFalse(self.task.execute_task())
        self.assertEqual(move.call_count, 9)
        self.assertEqual(move.call_args.args[0], task_module.INTERMEDIATE_JOINT_ANGLES[1])
        above.assert_not_called()
        visual.assert_not_called()

    def test_screw_hole_motion_failure_stops_before_vision_and_push(self):
        self._patch(self.task, "move_to_joint_pose", return_value=True)
        self._patch(self.task, "pickup_screw", return_value=True)
        self._patch(self.task, "move_to_screw_hole_above", return_value=False)
        visual = self._patch(self.task, "move_to_assembly_position", return_value=True)
        push = self._patch(self.task, "push_esd", return_value=True)
        self.assertFalse(self.task.execute_task())
        visual.assert_not_called()
        push.assert_not_called()

    def test_assembly_z_failure_stops_before_wait_and_screwdriver_push(self):
        self._patch(self.task, "move_to_joint_pose", return_value=True)
        self._patch(self.task, "pickup_screw", return_value=True)
        self._patch(self.task, "move_to_screw_hole_above", return_value=True)
        self._patch(self.task, "move_to_assembly_position", return_value=True)
        z_move = self._patch(self.task, "move_to_assembly_z", return_value=False)
        push = self._patch(self.task, "push_esd", return_value=True)

        self.assertFalse(self.task.execute_task())

        z_move.assert_called_once_with()
        push.assert_not_called()
        self.assertNotIn((60,), [call.args for call in task_module.time.sleep.call_args_list])

    def test_invalid_waypoint_is_rejected_before_any_motion(self):
        move = self._patch(self.task, "move_to_joint_pose", return_value=True)
        pickup = self._patch(self.task, "pickup_screw", return_value=True)
        nodes = (task_module.INTERMEDIATE_JOINT_ANGLES[0], [1, 2, 3],
                 task_module.INTERMEDIATE_JOINT_ANGLES[2])
        self.assertFalse(self.task.execute_task(intermediate_joint_angles=nodes))
        move.assert_not_called()
        pickup.assert_not_called()

    def test_visual_failure_stops_task_before_screwdriver_push(self):
        move = self._patch(self.task, "move_to_joint_pose", return_value=True)
        self._patch(self.task, "pickup_screw", return_value=True)
        above = self._patch(self.task, "move_to_screw_hole_above", return_value=True)
        visual = self._patch(self.task, "move_to_assembly_position", return_value=False)
        z_move = self._patch(self.task, "move_to_assembly_z", return_value=True)
        push = self._patch(self.task, "push_esd", return_value=True)
        place = self._patch(self.task, "place_screw", return_value=True)
        tighten = self._patch(self.task, "start_tightening", return_value=True)
        self._patch(self.task, "spin_screwdriver_after_pickup", return_value=True)
        approach_pickup, pickup, approach_assembly, legacy_assembly = (
            [float(value)] * 6 for value in [1, 2, 3, 99]
        )
        offset = (10, 20, 30)

        self.assertFalse(self.task.execute_task(
            approach_pickup, pickup, approach_assembly, legacy_assembly,
            wait_after_pickup=0, assembly_offset=offset, camera_index=2,
            motion_speed=50, motion_acc=50,
        ))

        self.assertEqual(
            [call.args[0] for call in move.call_args_list],
            [task_module.PHOTO_JOINT_ANGLES, *task_module.INTERMEDIATE_JOINT_ANGLES,
             approach_pickup, pickup, approach_pickup,
             *reversed(task_module.INTERMEDIATE_JOINT_ANGLES), task_module.PHOTO_JOINT_ANGLES],
        )
        above.assert_called_once_with(
            task_module.SCREW_HOLE_JOINT_ANGLES, 50, 50,
            tcp_reference=task_module.SCREW_HOLE_TCP_REFERENCE_POSE,
        )
        visual.assert_called_once_with(offset, 2)
        z_move.assert_not_called()
        push.assert_not_called()
        place.assert_not_called()
        tighten.assert_not_called()


class CameraPreviewTests(unittest.TestCase):
    def setUp(self):
        output = contextlib.redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)
        self.preview = task_module.CameraPreview(2)
        self.addCleanup(self.preview.release)

    def test_overlay_preserves_raw_image_and_labels_source_coordinates(self):
        frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
        with patch.object(task_module.ibvs.cv2, "putText", wraps=task_module.ibvs.cv2.putText) as text:
            view = self.preview.draw_preview(frame, 29.5)
        self.assertEqual(view.shape[:2], (720, 1280))
        self.assertTrue(np.any(view))
        self.assertFalse(np.any(frame))
        labels = [call.args[1] for call in text.call_args_list]
        self.assertIn("Center (image): (1920, 1080)", labels)
        self.assertIn("FPS: 29.5", labels)
        self.assertFalse(np.shares_memory(view, frame))

    def test_single_capture_owner_provides_fresh_unannotated_copies(self):
        frames = [np.zeros((24, 32, 3), dtype=np.uint8), np.ones((24, 32, 3), dtype=np.uint8)]
        camera = Mock()
        camera.read.side_effect = [(True, frames[0]), *[(True, frame) for frame in frames]]
        received = []

        def display(frame, fps):
            ret, raw = self.preview.read()
            self.assertTrue(ret)
            received.append(raw)
            self.assertFalse(np.shares_memory(raw, frame))
            if len(received) == 2:
                self.preview._stop.set()

        with patch.object(task_module.ibvs.cv2, "VideoCapture", return_value=camera) as open_camera, \
                patch.object(task_module.ibvs, "CAM_WIDTH", 32), \
                patch.object(task_module.ibvs, "CAM_HEIGHT", 24), \
                patch.object(self.preview, "_display", side_effect=display):
            self.preview._run()
        open_camera.assert_called_once_with(2, task_module.ibvs.cv2.CAP_DSHOW if __import__("os").name == "nt" else task_module.ibvs.cv2.CAP_ANY)
        self.assertEqual(camera.read.call_count, 3)
        camera.release.assert_called_once()
        np.testing.assert_array_equal(received[0], frames[0])
        np.testing.assert_array_equal(received[1], frames[1])
        self.assertFalse(self.preview.isOpened())

    def test_live_bbox_scales_from_source_pixels_and_preserves_raw_frame(self):
        frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
        with patch.object(task_module.time, "monotonic", return_value=100):
            self.preview.update_detection((2100, 1200, .93), (1800, 900, 2400, 1500), (3840, 2160))
            with patch.object(task_module.ibvs.cv2, "rectangle",
                              wraps=task_module.ibvs.cv2.rectangle) as rectangle:
                view = self.preview.draw_preview(frame, 30, self.preview._detection)
        self.assertEqual(rectangle.call_args.args[1:3], ((600, 300), (800, 500)))
        self.assertGreater(int(view[300, 650, 1]), 180)
        self.assertFalse(np.any(frame))

    def test_live_bbox_expires_clears_and_rejects_other_source_dimensions(self):
        frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
        with patch.object(task_module.time, "monotonic", return_value=100):
            self.preview.update_detection((2100, 1200, .93), (1800, 900, 2400, 1500), (3840, 2160))
        with patch.object(task_module.time, "monotonic", return_value=102), \
                patch.object(task_module.ibvs.cv2, "rectangle") as rectangle:
            self.preview.draw_preview(frame, 30, self.preview._detection)
            rectangle.assert_not_called()
        with patch.object(task_module.time, "monotonic", return_value=100), \
                patch.object(task_module.ibvs.cv2, "rectangle") as rectangle:
            self.preview.draw_preview(np.zeros((720, 1280, 3), dtype=np.uint8),
                                      30, self.preview._detection)
            rectangle.assert_not_called()
        self.preview.update_detection()
        self.assertIsNone(self.preview._detection)

    def test_every_hole_has_a_scaled_center_line_and_source_pixel_distance(self):
        frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
        holes = (((2550, 1350, .93), (2400, 1200, 2700, 1500)),
                 ((900, 1650, .8), (750, 1500, 1050, 1800)),
                 ((2850, 600, .7), None))
        with patch.object(task_module.time, "monotonic", return_value=100):
            self.preview.update_detection(*holes[0], (3840, 2160), holes)
            with patch.object(task_module.ibvs.cv2, "line", wraps=task_module.ibvs.cv2.line) as line, \
                    patch.object(task_module.ibvs.cv2, "putText", wraps=task_module.ibvs.cv2.putText) as text:
                view = self.preview.draw_preview(frame, 30, self.preview._detection)
        endpoints = [call.args[2] for call in line.call_args_list if call.args[1] == (640, 360)]
        self.assertEqual(endpoints, [(850, 450), (300, 550), (950, 200)])
        labels = [call.args[1] for call in text.call_args_list]
        for index, (hole, _) in enumerate(holes, 1):
            distance = np.hypot(hole[0] - 1920, hole[1] - 1080)
            self.assertIn(f"#{index} {distance:.1f} px", labels)
        self.assertGreater(int(view[405, 745, 1]), 180)  # 首条连线中点。
        self.assertFalse(np.any(frame))
        with patch.object(task_module.time, "monotonic", return_value=102), \
                patch.object(task_module.ibvs, "draw_detection_holes") as draw:
            self.preview.draw_preview(frame, 30, self.preview._detection)
            draw.assert_not_called()

    def test_outside_image_hole_gets_no_misleading_center_line(self):
        frame = np.zeros((600, 1000, 3), dtype=np.uint8)
        holes = (((-10, 300, .9), None), ((700, 380, .8), None))
        with patch.object(task_module.ibvs.cv2, "line", wraps=task_module.ibvs.cv2.line) as line:
            task_module.ibvs.draw_detection_holes(frame, holes)
        self.assertEqual([(call.args[1], call.args[2]) for call in line.call_args_list],
                         [((500, 300), (700, 380))])

    def test_detection_client_updates_shared_camera_window(self):
        import requests
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.jpg"
            frame = np.zeros((600, 1000, 3), dtype=np.uint8)
            self.assertTrue(task_module.ibvs.cv2.imwrite(str(path), frame))
            response = requests.Response()
            response.status_code = 200
            response._content = b'{"code":200,"data":{"all_holes":[{"center_x":700,"center_y":380,"conf":0.9,"x1":650,"y1":330,"x2":750,"y2":430},{"center_x":300,"center_y":450,"conf":0.7,"x1":270,"y1":420,"x2":330,"y2":480}]}}'
            with patch.object(task_module.ibvs, "cap", self.preview), \
                    patch.object(task_module.ibvs.requests, "post", return_value=response), \
                    patch.object(task_module.ibvs.cv2, "imshow") as show, \
                    patch.object(task_module.ibvs.cv2, "namedWindow"), \
                    patch.object(task_module.ibvs.cv2, "waitKey", return_value=-1), \
                    patch.object(task_module.ibvs.cv2, "getWindowProperty", return_value=1):
                self.assertEqual(task_module.ibvs.detect_hole(path), (700, 380, .9))
                self.preview._display(frame, 30)
            view = show.call_args.args[1]
            # 1000x600 -> 1280x720，边框上沿应为 y=396。
            self.assertGreater(int(view[396, 870, 1]), 180)
            self.assertGreater(int(view[408, 768, 1]), 180)
            self.assertGreater(int(view[450, 512, 1]), 180)
            self.assertFalse(np.any(frame))

    def test_read_waits_for_new_frame_instead_of_repeating_last_frame(self):
        with self.preview._condition:
            self.preview._opened = True
            self.preview._frame = np.zeros((2, 2, 3), dtype=np.uint8)
            self.preview._sequence = 1
        ret, first = self.preview.read()
        self.assertTrue(ret)
        finished = threading.Event()
        result = []

        def read_next():
            result.append(self.preview.read())
            finished.set()

        reader = threading.Thread(target=read_next, daemon=True)
        reader.start()
        self.assertFalse(finished.wait(timeout=0.03))
        with self.preview._condition:
            self.preview._frame = np.ones((2, 2, 3), dtype=np.uint8)
            self.preview._sequence = 2
            self.preview._condition.notify_all()
        self.assertTrue(finished.wait(timeout=1))
        reader.join(timeout=1)
        self.assertTrue(result[0][0])
        self.assertTrue(np.all(result[0][1] == 1))
        self.assertTrue(np.all(first == 0))

    def test_escape_or_close_hides_window_but_retains_capture_for_ibvs(self):
        for key, visible in ((27, 1), (-1, 0)):
            with self.subTest(key=key, visible=visible):
                preview = task_module.CameraPreview()
                preview._opened = True
                preview._frame = np.zeros((2, 2, 3), dtype=np.uint8)
                preview._sequence = 1
                with patch.object(task_module.ibvs.cv2, "namedWindow"), \
                        patch.object(task_module.ibvs.cv2, "imshow"), \
                        patch.object(task_module.ibvs.cv2, "waitKey", return_value=key), \
                        patch.object(task_module.ibvs.cv2, "getWindowProperty", return_value=visible), \
                        patch.object(task_module.ibvs.cv2, "destroyWindow") as destroy, \
                        patch.object(preview, "draw_preview", return_value=preview._frame):
                    preview._display(preview._frame, 30.0)
                self.assertFalse(preview._show_window)
                self.assertTrue(preview.isOpened())
                self.assertTrue(preview.read()[0])
                destroy.assert_called_once()
                preview.release()

    def test_camera_open_failure_releases_capture_and_returns_failure(self):
        camera = Mock()
        camera.isOpened.return_value = False
        with patch.object(task_module.ibvs.cv2, "VideoCapture", return_value=camera):
            self.assertFalse(self.preview.start())
        camera.release.assert_called_once()
        self.assertFalse(self.preview.isOpened())
        self.assertFalse(self.preview._thread.is_alive())


if __name__ == "__main__":
    unittest.main()
