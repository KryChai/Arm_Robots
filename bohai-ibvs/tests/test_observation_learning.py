"""Exercise the migrated observation pipeline without camera, service or robot access."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from assembly_learning.config import ObservationConfig, XYCalibration
from assembly_learning.focus import ServiceError, scan_focus
from assembly_learning.geometry import MeasurementError, PoseFeatures, ring_points
from assembly_learning.level import ControlSettings, Observation, RotationServo
from assembly_learning.runtime import LockedHoleClient, ObservationLearning
from assembly_learning.xy import RLSXY, XYLearningSettings, XYObservation
from servo_telemetry import RunTelemetry
import test_robot_esd_visual_assembly as baseline


POSE = [100., 200., 300., 0., 0., 0.]
K = [[500., 0., 80.], [0., 500., 60.], [0., 0., 1.]]


def config_data(model):
    return {
        "model": model, "camera_id": "sim", "camera_index": 0, "calibration_verified": True,
        "pose_convention": "axis_angle_deg", "image_size": [160, 120], "camera_matrix": K,
        "distortion": [0.] * 5, "ring_hole_count": 8, "ring_radius_mm": 40.,
        "expected_high_tcp": POSE, "tcp_offset": [0.] * 6,
        "calibration_focus": 100, "low_calibration_focus": 140,
        "focus": {"search_radius": 16, "coarse_step": 8, "fine_step": 2, "settle_s": 0},
    }


def load_config(directory, model="usb_hole11", **modes):
    path = Path(directory) / "calibration.json"
    path.write_text(json.dumps({**config_data(model), "cache_dir": directory}), encoding="utf-8")
    options = dict(focus_enabled=True, level_mode="off", xy_mode="fixed", observation_only=False)
    return ObservationConfig.load(path, detection_url=f"http://localhost/api/{model}_detect",
                                  image_size=(160, 120), **{**options, **modes})


class SyntheticCamera:
    camera_index = 0

    def __init__(self, peak):
        image = np.zeros((120, 160, 3), np.uint8)
        cv2.circle(image, (80, 60), 14, (255, 255, 255), 2)
        self.image, self.peak = image, peak
        self.focus = None
        self.sampled = []
        self.phases = []

    def check_open(self):
        pass

    def set_manual_focus(self, focus):
        self.focus = focus

    def get_current_focus(self):
        return 100 if self.focus is None else self.focus

    def fresh_frame(self):
        sigma = abs(self.focus-self.peak) / 2.
        return cv2.GaussianBlur(self.image, (0, 0), sigma) if sigma else self.image.copy()

    def focus_samples(self, count):
        self.sampled.append(self.focus)
        for _ in range(count):
            yield self.fresh_frame()

    def update_focus_preview(self, image=None, phase=None, *_args, **_kwargs):
        self.phases.append(phase)


class FocusMigrationTests(unittest.TestCase):
    def test_manual_focus_is_set_on_capture_thread_and_survives_autofocus_request(self):
        module = baseline.task_module
        cv = module.ibvs.cv2
        preview = module.CameraPreview()
        properties = {}
        writes = []
        frame = np.zeros((24, 32, 3), np.uint8)

        def set_property(prop, value):
            writes.append((prop, value, threading.get_ident()))
            properties[prop] = value
            return True

        def read_frame():
            time.sleep(.002)
            return True, frame

        capture = Mock(set=Mock(side_effect=set_property), get=Mock(side_effect=properties.get),
                       read=Mock(side_effect=read_frame))
        with (
            patch.object(preview, "_open_capture", return_value=capture),
            patch.object(preview, "_display"),
            patch.object(module.ibvs, "CAM_WIDTH", 32),
            patch.object(module.ibvs, "CAM_HEIGHT", 24),
            patch.object(module.ibvs, "AUTOFOCUS_CONTINUOUS", True),
        ):
            try:
                self.assertTrue(preview.start())
                preview.set_manual_focus(140)
                self.assertEqual(preview.get_current_focus(), 140)
                self.assertEqual(preview.autofocus({})["status"], "locked")
                self.assertEqual(preview.fresh_frame().shape, frame.shape)
                preview.release_manual_focus()
                self.assertEqual([(p, v) for p, v, _ in writes], [
                    (cv.CAP_PROP_AUTOFOCUS, 1), (cv.CAP_PROP_AUTOFOCUS, 0),
                    (cv.CAP_PROP_FOCUS, 140), (cv.CAP_PROP_AUTOFOCUS, 1),
                ])
                self.assertTrue(all(owner == preview._thread.ident for _, _, owner in writes))
            finally:
                preview.release()

    def test_severe_defocus_uses_fixed_roi_then_edge_scores_with_saved_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            config = load_config(directory)
            camera = SyntheticCamera(112)
            requests = []

            def detect(_frame):
                requests.append(camera.focus)
                if abs(camera.focus-camera.peak) > 4:
                    raise MeasurementError("defocused")
                return np.array([[80., 60.]]), np.array([14.])

            client = SimpleNamespace(count=1, detect=detect)
            cached = dict(version=2, focus=100, geometry_verified=True, workpoint="low",
                          reference_pose=POSE, reference_points=[[80, 60]],
                          fingerprint=config.fingerprint, anchor_focus=100, camera_id="sim")
            result, _ = scan_focus(config, camera, client, cached, POSE, workpoint="low", anchor=100)
            self.assertEqual(result["focus"], 112)
            self.assertTrue(result["geometry_verified"])
            self.assertEqual(result["reference_source"], "saved")
            self.assertGreater(len(result["coarse_scores"]), len(set(requests)))
            self.assertIn("Coarse search", camera.phases)

    def test_recovered_low_focus_builds_pixel_reference_without_prior_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            config = load_config(directory)
            camera = SyntheticCamera(152)
            runtime = ObservationLearning(config, camera, "http://localhost/api/usb_hole11_detect", Mock())
            robot = Mock(get_current_tcp_pose=Mock(return_value=POSE), get_tcp_offset=Mock(return_value=[0.] * 6))
            tracker = Mock(target_id=3, frame_number=0, last_measurement_bbox=(65., 45., 95., 75.))

            def measure(path, **options):
                self.assertEqual(path.suffix, ".png")
                self.assertEqual(options, {})
                tracker.frame_number += 1
                return (80., 60., .95) if abs(camera.focus-camera.peak) <= 4 else None

            tracker.measure.side_effect = measure
            self.assertTrue(runtime.prepare_low(robot, tracker, directory))
            root = Path(directory) / config.fingerprint
            data = json.loads((root / "low.json").read_text(encoding="utf-8"))
            self.assertEqual(data["focus"], 152)
            self.assertTrue(data["geometry_verified"])
            self.assertEqual(data["reference_source"], "search")
            self.assertIsNotNone(cv2.imread(data["image"]))
            self.assertEqual(camera.focus, 152)
            self.assertIsNone(camera.phases[-1])

    def test_low_focus_requires_original_target_and_does_not_choose_nearest(self):
        with tempfile.TemporaryDirectory() as directory:
            tracker = Mock(target_id=3, frame_number=0)
            client = LockedHoleClient(tracker, Path(directory), 20)

            def switch(*_args, **_kwargs):
                tracker.target_id = 7
                return 80., 60., .95

            tracker.measure.side_effect = switch
            with self.assertRaises(MeasurementError):
                client.detect(np.zeros((120, 160, 3), np.uint8))


class CalibrationMigrationTests(unittest.TestCase):
    def test_both_workpiece_models_select_their_ellipse_routes(self):
        with tempfile.TemporaryDirectory() as directory:
            for model in ("usb_hole7", "usb_hole11"):
                config = load_config(directory, model, level_mode="measure")
                runtime = ObservationLearning(config, SyntheticCamera(100), f"http://localhost/api/{model}_detect",
                                              Mock())
                self.assertEqual(runtime.ellipse.url, f"http://localhost/api/{model}_ellipse_refine")

    def test_active_level_requires_diagnostic_mode_and_camera_extrinsics(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "主动调平"):
                load_config(directory, level_mode="active")

    def test_plane_pose_and_rotation_servo_with_measured_feedback(self):
        with tempfile.TemporaryDirectory() as directory:
            config = load_config(directory, level_mode="measure")
            view = config.camera
            model = ring_points(8, 40.)
            pixels, _ = cv2.projectPoints(model, np.deg2rad([2., -1., 0.]),
                                         np.array([0., 0., 500.]), view.K, view.D)
            _, details = PoseFeatures(view, 8, 40.)(pixels.reshape(-1, 2))
            self.assertAlmostEqual(details["tilt_deg"], np.hypot(2., 1.), places=3)

        pose = np.array([0., 0., 300., 2., -1., 0.])
        frame_id = 0
        log = Mock()

        def measure():
            nonlocal frame_id
            frame_id += 1
            return Observation(np.deg2rad(pose[3:5]), pose.copy(), frame_id, time.perf_counter(), [0., 0.])

        def move(target):
            pose[:] = target

        controller = RotationServo(measure, lambda: pose.copy(), move, np.deg2rad([.35, .35]),
                                   ControlSettings(), record=log)
        final = controller.run()
        self.assertLess(np.linalg.norm(final[3:5]), .35)
        self.assertEqual(final[:3], [0., 0., 300.])
        self.assertIn("rotation_calibration", [entry.args[0] for entry in log.call_args_list])

    def test_raw_pixel_rls_uses_only_compatible_actual_motion_pairs(self):
        learner = RLSXY(np.diag([10., 10.]), XYLearningSettings(mode="online"))
        before = XYObservation([100., 120.], POSE, 1, 1., .2, "low:3:140")
        after = XYObservation([106., 120.], [100.5, *POSE[1:]], 2, 2., .2, "low:3:140")
        self.assertTrue(learner.update(before, after, now=2.)["accepted"])
        self.assertGreater(learner.J[0, 0], 10.)
        matrix = learner.J.copy()
        recovered = XYObservation([112., 120.], [101., *POSE[1:]], 3, 3., .2, "low:3:140", False)
        self.assertFalse(learner.update(after, recovered, now=3.)["accepted"])
        np.testing.assert_array_equal(learner.J, matrix)

    def test_online_xy_probe_fits_actual_feedback_and_returns_to_observation_point(self):
        with tempfile.TemporaryDirectory() as directory:
            config = replace(load_config(directory), focus_enabled=False,
                             xy_settings=XYLearningSettings(mode="online"),
                             high_xy=XYCalibration(100, probe_mm=.5))
            camera = SyntheticCamera(100)
            runtime = ObservationLearning(config, camera, "http://localhost/api/usb_hole11_detect", Mock())
            actual = np.array(POSE)
            origin = np.array(POSE)
            true_j = np.array([[11., .8], [.1, -9.]])
            robot = Mock(get_current_tcp_pose=Mock(side_effect=lambda: actual.tolist()),
                         get_tcp_offset=Mock(return_value=[0.] * 6))
            tracker = Mock(target_id=7, frame_number=0, last_measurement_backend_id=7,
                           last_measurement_direct=True)

            def move(target):
                actual[:] = origin + (np.array(target)-origin)*.96

            def measure(_hint):
                tracker.frame_number += 1
                center = np.array([80., 60.]) + true_j @ (actual[:2]-origin[:2])
                return *center, .95

            runtime.prepare_high(robot, Mock())
            stage = runtime.start_xy("high", robot, tracker, true_j, move, measure)
            self.assertEqual(tracker.frame_number, 9)
            np.testing.assert_allclose(stage.matrix, true_j, atol=1e-10)
            np.testing.assert_array_equal(actual, origin)

    def test_observation_audit_does_not_interrupt_regular_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            telemetry = RunTelemetry(directory, source="simulation")
            telemetry.record_observation("xy_learning", accepted=True, J=[[1., 0.], [0., 1.]])
            telemetry.record("vision", u_px=80.)
            telemetry.close("reported_success")
            lines = [json.loads(line) for line in telemetry.audit_path.read_text(encoding="utf-8").splitlines()]
            event = next(item for item in lines if item["type"] == "observation_learning")
            self.assertEqual(event["details"]["J"], [[1., 0.], [0., 1.]])
            self.assertTrue(any(item["type"] == "sample" and item["row"]["event"] == "vision" for item in lines))


class LowFocusWorkflowTests(baseline._RobotFixture):
    def test_low_focus_and_xy_probe_use_detection_observations(self):
        module = baseline.task_module
        detector = module.ibvs.SingleHoleDetection(8)
        self.task._tracking = Mock(target_id=8)
        self.detect.return_value = ((1920., 1080., .95), (1900., 1060., 1940., 1100.))
        with tempfile.TemporaryDirectory() as directory:
            client = LockedHoleClient(detector, Path(directory), 24)
            points, radii = client.detect(np.zeros((2160, 3840, 3), np.uint8))
        np.testing.assert_array_equal(points, [[1920., 1080.]])
        np.testing.assert_array_equal(radii, [20.])

        def start_xy(stage, robot, observations, matrix, move, measure):
            self.assertEqual(stage, "low")
            self.assertIs(observations, detector)
            self.assertEqual(measure(None), (1920., 1080., .95))
            return None

        self.task.observation_learning = Mock(start_xy=start_xy)
        self.task._start_xy_learning("low", Mock(), self.tcp_offset, detector, module.ibvs.J)
        self.assertEqual(detector.frame_number, 2)
        self.assertTrue(detector.last_measurement_direct)
        self.assertTrue(all(call.kwargs["with_bbox"] for call in self.detect.call_args_list))
        self.task._tracking.measure.assert_not_called()

    def test_photo_cycle_starts_low_view_immediately_after_verified_arrival(self):
        module = baseline.task_module
        events = []
        for action in ("_move_joint_waypoints", "move_to_joint_pose", "pickup_screw",
                       "spin_screwdriver_after_pickup", "coarse_align_at_photo"):
            self._patch(self.task, action, return_value=True)
        self._patch(module.time, "sleep", side_effect=lambda seconds: events.append(("sleep", seconds)))
        self._patch(self.task, "approach_fine_alignment",
                    side_effect=lambda: events.append(("arrived",)) or True)
        self._patch(self.task, "move_to_assembly_position",
                    side_effect=lambda *_: events.append(("low_view",)) or False)

        self.assertFalse(self.task.execute_task(photo_approach=True))
        self.assertEqual(events[events.index(("arrived",)):], [("arrived",), ("low_view",)])

    def test_low_focus_runs_after_direct_descent_before_handoff_and_servo(self):
        module = baseline.task_module
        self.task._photo_cycle_active = True
        events = []
        tracking = Mock(target_id=3)
        self.task._tracking = tracking
        self.detect.side_effect = lambda *_args, **_kwargs: events.append("handoff") or (1920., 1080., .95)

        def prepare_low(robot, tracker, _directory):
            self.assertEqual(robot.get_current_tcp_pose()[2], module.FINE_APPROACH_Z_MM)
            self.assertIsInstance(tracker, module.ibvs.SingleHoleDetection)
            self.assertEqual(tracker.target_id, tracking.target_id)
            events.append("focus")
            return True

        self.task.observation_learning = Mock(prepare_low=prepare_low)
        self._patch(self.task, "_servo_align", side_effect=lambda *_: events.append("servo") or self.tcp.copy())
        self._patch(module.ibvs, "capture_detection_image")
        self.assertTrue(self.task.approach_fine_alignment())
        self.assertEqual(events, [])
        self.capture.assert_not_called()
        self.assertTrue(self.task.move_to_assembly_position([1, 2, 0]))
        self.assertEqual(events, ["focus", "handoff", "servo"])
        tracking.measure.assert_not_called()
        self.capture.assert_called_once_with(prefix="HANDOFF", autofocus=False)
        baseline.fake_sdk.cr_move_line.assert_called_once()

    def test_low_focus_failure_blocks_handoff_and_all_xy_motion(self):
        self.task._photo_cycle_active = True
        self.task._tracking = Mock(target_id=3)
        self.task.observation_learning = Mock(prepare_low=Mock(side_effect=ServiceError("geometry")))
        self.assertFalse(self.task.move_to_assembly_position([1, 2, 0]))
        self.capture.assert_not_called()
        baseline.fake_sdk.cr_move_joint.assert_not_called()
