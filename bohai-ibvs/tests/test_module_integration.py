"""Independent focus, XY learning and leveling entrypoints without hardware."""
import json
from pathlib import Path
import tempfile
from unittest.mock import Mock, patch
import unittest

import numpy as np

from assembly_learning.config import ObservationConfig
from assembly_learning.detection import DetectionArrayClient
from assembly_learning.geometry import CameraModel, ImageFrame
from assembly_learning.geometry import MeasurementError
from assembly_learning.runtime import ObservationLearning
import test_robot_esd_visual_assembly as baseline
from test_observation_learning import POSE, SyntheticCamera, config_data


class ModuleIntegrationTests(unittest.TestCase):
    def load(self, model="usb_hole11", **options):
        settings = dict(focus_enabled=False, level_mode="off", xy_mode="fixed", observation_only=False)
        settings.update(options)
        return ObservationConfig.load(detection_url=f"http://localhost/api/{model}_detect", image_size=(160, 120),
                                      **settings)

    def write(self, directory, name, data):
        path = Path(directory) / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_modules_load_individually_or_together_and_ignore_disabled_module_files(self):
        with tempfile.TemporaryDirectory() as directory:
            focus = self.write(directory, "focus.json", {"high_focus": 100, "low_focus": 140})
            xy = self.write(directory, "xy.json", {"low_xy": {"probe_mm": .4}})
            level = self.write(directory, "level.json", config_data("usb_hole11"))
            for use_focus in (False, True):
                for use_xy in (False, True):
                    for use_level in (False, True):
                        with self.subTest(focus=use_focus, xy=use_xy, level=use_level):
                            cfg = self.load(focus_enabled=use_focus, xy_mode="online" if use_xy else "fixed",
                                            level_mode="measure" if use_level else "off",
                                            focus_path=focus if use_focus else Path(directory)/"absent-focus.json",
                                            xy_path=xy if use_xy else Path(directory)/"absent-xy.json",
                                            level_path=level if use_level else Path(directory)/"absent-level.json")
                            self.assertIsInstance(cfg.camera, CameraModel if use_level else ImageFrame)
                            runtime = ObservationLearning(cfg, SyntheticCamera(100), "http://localhost/api/usb_hole11_detect", Mock())
                            self.assertEqual(runtime.ellipse is not None, use_level)
                            self.assertEqual(runtime.focus_client is not None, use_focus)

    def test_focus_cache_is_independent_of_xy_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            focus = self.write(directory, "focus.json", {"high_focus": 100})
            xy = self.write(directory, "xy.json", {"low_xy": {"probe_mm": .4}})
            focus_only = self.load(focus_enabled=True, focus_path=focus)
            combined = self.load(focus_enabled=True, focus_path=focus, xy_mode="online", xy_path=xy)
            self.assertEqual(focus_only.focus_fingerprint, combined.focus_fingerprint)

    def test_focus_detection_count_is_scoped_to_each_search(self):
        client = DetectionArrayClient("http://localhost/api/usb_hole11_detect", (160, 120))
        image = np.zeros((120, 160, 3), dtype=np.uint8)
        hole = dict(center_x=80., center_y=60., conf=.95)
        responses = [Mock(status_code=200, json=Mock(return_value={"code": 200, "data": {"all_holes": holes}}))
                     for holes in ([hole], [hole, hole], [hole, hole])]
        with patch("assembly_learning.detection.post_image", side_effect=responses):
            client.detect(image)
            with self.assertRaisesRegex(MeasurementError, "孔数改变"):
                client.detect(image)
            client.begin_search()
            self.assertEqual(len(client.detect(image)[0]), 2)

    def test_focus_only_search_bootstraps_reference_using_detection_for_both_models(self):
        for model in ("usb_hole7", "usb_hole11"):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as directory:
                path = self.write(directory, "focus.json", {"cache_dir": directory, "high_focus": 100,
                                                           "focus": {"settle_s": 0, "search_radius": 16}})
                cfg = self.load(model, focus_enabled=True, focus_path=path)
                camera = SyntheticCamera(112)
                runtime = ObservationLearning(cfg, camera, f"http://localhost/api/{model}_detect", Mock())
                robot = Mock(get_current_tcp_pose=Mock(return_value=POSE), get_tcp_offset=Mock(return_value=[0.]*6))
                def response(url, filename, content, **kwargs):
                    self.assertEqual(url, f"http://localhost/api/{model}_detect")
                    holes = [dict(center_x=80., center_y=60., conf=.95)] if abs(camera.focus-112) <= 4 else []
                    return Mock(status_code=200, json=Mock(return_value={"code": 200, "data": {"all_holes": holes}}))
                move = Mock()
                with patch("assembly_learning.detection.post_image", side_effect=response):
                    self.assertTrue(runtime.prepare_high(robot, move))
                self.assertEqual(runtime.focus, 112)
                move.assert_not_called()
                record = json.loads((Path(directory)/cfg.focus_fingerprint/"high.json").read_text(encoding="utf-8"))
                self.assertEqual(record["reference_source"], "search")
                self.assertTrue(record["geometry_verified"])

    def test_xy_only_initializes_from_actual_probe_motion_without_camera_calibration_or_prior_matrix(self):
        cfg = self.load(xy_mode="online")
        camera = SyntheticCamera(100)
        runtime = ObservationLearning(cfg, camera, "http://localhost/api/usb_hole11_detect", Mock())
        pose = np.array(POSE)
        origin = pose.copy()
        actual_j = np.array([[11., .8], [.1, -9.]])
        robot = Mock(get_current_tcp_pose=Mock(side_effect=lambda: pose.tolist()),
                     get_tcp_offset=Mock(return_value=[0.]*6))
        tracker = Mock(target_id=3, frame_number=0, last_measurement_backend_id=3, last_measurement_direct=True)
        runtime.prepare_high(robot, Mock())
        def measure(hint):
            self.assertIsNone(hint)
            tracker.frame_number += 1
            return *np.array([80.,60.]) + actual_j @ (pose[:2]-origin[:2]), .95
        def move(target):
            pose[:] = target
        stage = runtime.start_xy("high", robot, tracker, np.zeros((2, 2)), move, measure)
        np.testing.assert_allclose(stage.matrix, actual_j, atol=1e-10)
        np.testing.assert_allclose(pose, origin)
        self.assertIsNone(runtime.ellipse)
        self.assertIsNone(runtime.focus_client)
        self.assertEqual(camera.focus, 100)

    def test_xy_only_shadow_uses_existing_estimate_without_probe_motion(self):
        cfg = self.load(xy_mode="shadow")
        runtime = ObservationLearning(cfg, SyntheticCamera(100), "http://localhost/api/usb_hole11_detect", Mock())
        robot = Mock(get_current_tcp_pose=Mock(return_value=POSE), get_tcp_offset=Mock(return_value=[0.]*6))
        runtime.prepare_high(robot, Mock())
        tracker = Mock(target_id=3)
        move, measure = Mock(), Mock()
        matrix = np.diag([10., 10.])
        stage = runtime.start_xy("high", robot, tracker, matrix, move, measure)
        np.testing.assert_array_equal(stage.matrix, matrix)
        move.assert_not_called()
        measure.assert_not_called()

    def test_xy_only_releases_high_focus_then_refocuses_and_locks_at_low_height(self):
        cfg = self.load(xy_mode="online")
        camera = Mock(camera_index=0, get_current_focus=Mock(side_effect=[100, 140]))
        autofocus = Mock()
        runtime = ObservationLearning(cfg, camera, "http://localhost/api/usb_hole11_detect", Mock(), autofocus=autofocus)
        robot = Mock(get_current_tcp_pose=Mock(return_value=POSE), get_tcp_offset=Mock(return_value=[0.]*6))
        runtime.prepare_high(robot, Mock())
        with tempfile.TemporaryDirectory() as directory:
            runtime.prepare_low(robot, Mock(target_id=3), directory)
        self.assertEqual(autofocus.call_count, 2)
        self.assertEqual([call.args[0] for call in camera.set_manual_focus.call_args_list], [100, 140])
        camera.release_manual_focus.assert_called_once()
        self.assertEqual(runtime.focus, 140)

    def test_cli_starts_focus_and_xy_modules_independently_without_config_files(self):
        module = baseline.task_module
        for flags in (["--focus-learning"], ["--xy-learning", "online"],
                      ["--focus-learning", "--xy-learning", "shadow"]):
            with self.subTest(flags=flags), patch.object(module, "main", return_value=0) as run:
                self.assertEqual(module.run_cli([*flags, "--no-telemetry"]), 0)
                cfg = run.call_args.kwargs["observation_config"]
                self.assertIsInstance(cfg.camera, ImageFrame)

    def test_level_still_requires_its_geometry_and_conflicting_devices_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "调平"):
            self.load(level_mode="measure")
        with tempfile.TemporaryDirectory() as directory:
            a = self.write(directory, "focus.json", {"camera_id": "A"})
            b = self.write(directory, "xy.json", {"camera_id": "B"})
            with self.assertRaisesRegex(ValueError, "camera_id"):
                self.load(focus_enabled=True, xy_mode="online", focus_path=a, xy_path=b)
