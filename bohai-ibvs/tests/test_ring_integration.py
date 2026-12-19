"""No hardware: new orchestration with dev near-view and circle controllers."""
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import test_robot_esd_visual_assembly as baseline
from test_circle_center_servo import hole
from photo_coarse_control import exponential_gain, photo_step
from servo_telemetry import RunTelemetry
from plot_servo_run import load_run, summarize

with patch.dict(sys.modules, {"robot_esd_pick_assembly_task": baseline.task_module}):
    from cover_assembly import workflow as cover
    from rotary_assembly import workflow as rotary

from rotary_assembly import waypoints as rotary_waypoints

_DETECT_HOLE = baseline.task_module.ibvs.detect_hole


class RingIntegrationTests(baseline._RobotFixture):
    def test_cover_entrypoint_passes_its_waypoints_and_uses_hole7(self):
        module = baseline.task_module
        previous_url = module.ibvs.YOLO_API_URL
        previous_hole_count = module.RUN_HOLE_COUNT
        self._patch(module, "CameraPreview")
        self._patch(module, "connect_robot", return_value=123)
        self._patch(module, "connect_esd")
        self._patch(module, "disconnect_robot")
        self._patch(module, "disconnect_esd")
        task = self._patch(module, "RobotESDPickAssemblyTask").return_value
        self._patch(module.ibvs, "detect_hole", new=_DETECT_HOLE)
        request = self._patch(module.ibvs, "_request_detection", side_effect=[
            {"data": {"max_conf_hole": None}}, {"data": {"hole": None}},
        ])
        self._patch(module.ibvs, "save_detection_image")

        def execute(**options):
            self.assertEqual(options["hole_count"], 3)
            self.assertEqual(options["photo_joint_angles"], cover.waypoints.PHOTO_JOINT_ANGLES)
            self.assertEqual(options["intermediate_joint_angles"], cover.waypoints.INTERMEDIATE_JOINT_ANGLES)
            self.assertEqual(options["approach_pickup_joint_angles"], cover.waypoints.APPROACH_PICKUP_JOINT_ANGLES)
            self.assertEqual(options["pickup_joint_angles"], cover.waypoints.PICKUP_JOINT_ANGLES)
            self.assertEqual(options["finish_joint_angles"], cover.waypoints.FINISH_JOINT_ANGLES)
            self.assertEqual(options["assembly_offset"], cover.waypoints.ASSEMBLY_OFFSET_MM)
            module.ibvs.detect_hole("frame.jpg")
            module.ibvs.detect_nearest_hole("frame.jpg")
            session = module.ibvs.HoleTrackingSession()
            self.assertEqual(session.detection_url, cover.YOLO_API_URL)
            self.assertTrue(session.url.endswith("/api/usb_hole7_track"))
            self.assertTrue(session.refine_url.endswith("/api/usb_hole7_circle_refine"))
            return True

        task.execute_ring_task.side_effect = execute
        self.assertEqual(cover.main(["--no-telemetry", "--hole-count", "3"]), 0)
        task.execute_ring_task.assert_called_once()
        self.assertEqual([call.args[1].rsplit("/", 1)[-1] for call in request.call_args_list],
                         ["usb_hole7_detect", "usb_hole7_nearest_hole"])
        self.assertEqual(module.ibvs.YOLO_API_URL, previous_url)
        self.assertEqual(module.RUN_HOLE_COUNT, previous_hole_count)

    def test_rotary_entrypoint_uses_rotary_config(self):
        module = baseline.task_module
        self._patch(module.ibvs, "YOLO_API_URL", module.ibvs.DEFAULT_DETECTION_URL)
        for name in ("FINE_SETTINGS", "CIRCLE_REFINE_URL", "CIRCLE_PLOTS_ENABLED"):
            self._patch(module.ibvs, name, new=getattr(module.ibvs, name))
        self._patch(module, "RUN_HOLE_COUNT", new=module.RUN_HOLE_COUNT)
        self._patch(module, "CameraPreview")
        self._patch(module, "connect_robot", return_value=123)
        self._patch(module, "connect_esd")
        self._patch(module, "disconnect_robot")
        self._patch(module, "disconnect_esd")
        task = self._patch(module, "RobotESDPickAssemblyTask").return_value

        def execute(**options):
            self.assertTrue(module.ibvs.YOLO_API_URL.endswith("/api/usb_hole11_detect"))
            self.assertEqual(options["photo_joint_angles"], rotary_waypoints.PHOTO_JOINT_ANGLES)
            self.assertEqual(options["finish_joint_angles"], rotary_waypoints.FINISH_JOINT_ANGLES)
            self.assertEqual(options["assembly_offset"], rotary_waypoints.ASSEMBLY_OFFSET_MM)
            return True

        task.execute_ring_task.side_effect = execute
        self.assertEqual(rotary.main(["--no-telemetry", "--alignment-mode", "coarse-only"]), 0)
        task.execute_ring_task.assert_called_once()

    def test_cover_rejects_hole11_before_opening_hardware(self):
        camera = self._patch(baseline.task_module, "CameraPreview")
        for argument, operation in (("--yolo-api-url", "detect"),
                                    ("--circle-refine-url", "circle_refine")):
            with self.subTest(argument=argument), self.assertRaises(SystemExit):
                cover.main(["--no-telemetry", argument, f"http://localhost:8001/api/usb_hole11_{operation}"])
        camera.assert_not_called()

    def test_exponential_is_unlimited_and_matches_plot_parameters(self):
        from plot_coarse_gain import read_gain_parameters, gain_at_distance
        module=baseline.task_module
        # A fixed synthetic response tests the missing step cap independently of camera calibration.
        gain, delta = photo_step([200, 0], np.diag([-5.0, 5.0]),
                                 tolerance=module.COARSE_ALIGN_TOL_PX,
                                 minimum=module.COARSE_GAIN_MIN, maximum=module.COARSE_GAIN_MAX,
                                 scale=module.COARSE_GAIN_SCALE_PX)
        self.assertAlmostEqual(gain, 0.7533147441)
        self.assertGreater(np.linalg.norm(delta),20)
        self.assertAlmostEqual(float(gain_at_distance(200,read_gain_parameters())),gain)
        with self.assertRaises(ValueError):
            photo_step([1,0],np.zeros((2,2)))

    def test_real_twelve_cycle_with_dev_circle_refinement_and_telemetry(self):
        module=baseline.task_module
        self._patch(module.ibvs,"FINE_ENABLED",True)
        self._patch(module,"COARSE_J",self.task_module_matrix())
        self._patch(module.ibvs, "J", module.ibvs.FINE_J)
        self.imread.return_value = np.zeros((2160, 3840, 3), dtype=np.uint8)
        self.joint_motion_tcp=[100.,200.,300.,10.,20.,30.]
        taught={tuple(module.PHOTO_JOINT_ANGLES),tuple(module.APPROACH_PICKUP_JOINT_ANGLES),
                tuple(module.PICKUP_JOINT_ANGLES),*[tuple(x) for x in module.INTERMEDIATE_JOINT_ANGLES]}
        original=self.task.move_to_joint_pose
        def taught_move(joints,*args,**kwargs):
            if tuple(joints) in taught:
                self.pending_tcp=None
            return original(joints,*args,**kwargs)
        self._patch(self.task,"move_to_joint_pose",side_effect=taught_move)
        def target():
            angle=len(self.task.completed_hole_poses)*2*np.pi/12
            return np.array([100+10*np.cos(angle),200+10*np.sin(angle)])
        self.capture.side_effect = lambda prefix="IMG", **kwargs: f"{prefix}.jpg"
        sessions = set()
        stages = set()

        def track(image, url, params):
            stages.add(image)
            jacobian = module.COARSE_J if image == "PHOTO_COARSE.jpg" else module.ibvs.J
            u, v = np.array([1920, 1080]) + jacobian @ (np.asarray(self.tcp[:2]) - target())
            if image != "PHOTO_COARSE.jpg":
                self.assertTrue(url.endswith("/api/usb_hole11_detect"))
                self.assertEqual(params, {"conf": .5})
                self.assertEqual(self.tcp[2], module.FINE_APPROACH_Z_MM)
                return {"data": {"max_conf_hole": dict(center_x=u, center_y=v, conf=.95)}}
            self.assertTrue(url.endswith("/api/usb_hole11_track"))
            self.assertEqual(params["conf"], .7)
            sessions.add(params["session_id"])
            next_id = len(self.task.completed_hole_poses) + 1
            selected = self.task._tracking.target_id
            self.assertIn(selected, (None, next_id))
            holes = [dict(hole_id=next_id, center_x=u, center_y=v, conf=.35, missing=False)]
            if selected is not None and next_id < 12:
                # After lock, a different hole can be closer on the new frame.
                holes.append(dict(hole_id=next_id + 1, center_x=1920, center_y=1080,
                                  conf=.99, missing=False))
            if next_id > 1:
                # A model false positive on a finished slot must not be selected again.
                holes.append(dict(hole_id=next_id - 1, center_x=1920, center_y=1080,
                                  conf=.99, missing=False))
            return {"data": {"holes": holes}}

        self._patch(module.ibvs, "_request_detection", side_effect=track)
        self._patch(module.ibvs, "detect_hole", new=_DETECT_HOLE)
        self._patch(module.ibvs, "capture_detection_image")
        self._patch(module.ibvs, "save_detection_image")
        def circle(image,hint):
            center=np.array([1920.,1080.])+module.ibvs.FINE_J@(np.asarray(self.tcp[:2])-target())
            np.testing.assert_allclose(hint, center)
            # A fitted rim centre can differ from the detection-box centre.
            return hole(center=center + [6., 0.], detection=center)
        for name in ("pickup_screw","spin_screwdriver_after_pickup","push_esd","place_screw",
                     "start_tightening","stop_tightening","release_esd"):
            self._patch(self.task,name,return_value=True)
        self.task.esd.isConnected.return_value=True
        config={"hole_count":12,"align_tol_px":2.,**module.ibvs.configure_servo()}
        with tempfile.TemporaryDirectory() as directory:
            recorder=RunTelemetry(directory,source="simulation",config=config)
            self.task.telemetry=recorder
            try:
                with patch.object(module.ibvs.CircleRefinementClient,"measure",side_effect=circle):
                    success=self.task.execute_ring_task(hole_count=12, assembly_offset=[-18.12,86.57,0])
                self.assertTrue(success)
            finally:
                recorder.close("reported_success" if len(self.task.completed_hole_poses)==12 else "failed")
            run=load_run(recorder.directory)
        self.assertEqual(len(self.task.completed_hole_poses),12)
        self.assertEqual(len(sessions), 1)
        self.assertEqual(stages, {"PHOTO_COARSE.jpg", "HANDOFF.jpg", "IMG.jpg"})
        self.assertIsNone(self.task._tracking)
        summary=summarize(run)
        self.assertEqual(summary["completed_holes"],12)
        self.assertTrue(summary["ring_completed"])
        self.assertEqual(summary["tracking"]["locked_hole_ids"], list(range(1, 13)))
        tracking_rows = [row for row in run.rows if row["event"] == "tracking_frame"]
        self.assertEqual([row["tracking_frame"] for row in tracking_rows], list(range(1, len(tracking_rows)+1)))
        self.assertEqual({row["tracking_session_id"] for row in tracking_rows}, sessions)
        self.assertEqual({row["phase"] for row in tracking_rows}, {"photo_coarse"})
        self.assertEqual([row["target_hole_id"] for row in run.rows if row["event"] == "hole_complete"],
                         list(range(1, 13)))
        self.assertTrue(all(h["alignment_reached"] for h in summary["holes"]))
        self.assertEqual({r["phase"] for r in run.rows if r["event"]=="vision"},
                         {"photo_coarse","servo_align","circle_fine"})
        photo=[r for r in run.rows if r["phase"]=="photo_coarse" and r["event"]=="control"]
        self.assertTrue(photo)
        self.assertTrue(any(r["selected_step_mm"] > 2.0 for r in photo))
        self.assertTrue(all(np.isnan(r["step_limit_mm"]) and r["step_limited"] == 0 and
                            r["selected_step_mm"] == r["requested_step_mm"] for r in photo))
        fine=[r for r in run.rows if r["phase"]=="circle_fine" and r["event"]=="control"]
        self.assertTrue(fine)
        self.assertTrue(all(r["selected_step_mm"] <= .500001 and .45 <= r["effective_gain"] <= .70
                            for r in fine))
        observations=[r["iteration"] for r in run.rows if r["event"]=="vision"]
        self.assertEqual(observations,sorted(set(observations)))
        from matplotlib import pyplot as plt
        from plot_panels import draw_servo,draw_robot
        for draw in (draw_servo,draw_robot):
            figure=plt.figure(figsize=(15,10))
            try:
                draw(figure,run)
                figure.canvas.draw()
                for axis in figure.axes:
                    for line in axis.lines:
                        self.assertEqual(len(line.get_xdata()),len(line.get_ydata()))
            finally:
                plt.close(figure)


    def task_module_matrix(self):
        return np.array([[0.,10.],[10.,0.]])

    def test_ring_failure_stops_count_and_next_cycle(self):
        def cycle(**options):
            self.task.last_aligned_tcp=[10*len(self.task.completed_hole_poses),0,141.24,0,0,0]
            self.task._tracking.target_id = len(self.task.completed_hole_poses) + 1
            return len(self.task.completed_hole_poses)<2
        execute=self._patch(self.task,"execute_task",side_effect=cycle)
        self.assertFalse(self.task.execute_ring_task())
        self.assertEqual(execute.call_count,3)
        self.assertEqual(len(self.task.completed_hole_poses),2)
        self.assertTrue(execute.call_args.kwargs["photo_approach"])
        self.assertIsNone(self.task._tracking)

    def test_duplicate_is_blocked_before_offset(self):
        self.task.completed_hole_poses=[self.tcp.copy()]
        self.assertFalse(self.task.move_to_assembly_position([1,2,0]))
        self.assertEqual(self.motion_targets,[])

    def test_schema_two_and_three_history_remains_readable(self):
        import csv
        import json
        from servo_telemetry import VERSION2_FIELDS, VERSION3_FIELDS
        for version, fields in ((2, VERSION2_FIELDS), (3, VERSION3_FIELDS)):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "metadata.json").write_text(json.dumps({"schema_version": version, "config": {}}))
                with (root / "samples.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerow({"event": "vision", "phase": "servo_align", "iteration": 1, "error_norm_px": 3})
                run = load_run(root)
                self.assertEqual(run.rows[0]["error_norm_px"], 3)
                self.assertNotIn("tracking", summarize(run))

    def test_no_hole_blocks_descent(self):
        module=baseline.task_module
        self.joints=list(module.PHOTO_JOINT_ANGLES)
        nearest=self._patch(module.ibvs,"detect_nearest_hole",return_value=None)
        self.assertFalse(self.task.coarse_align_at_photo())
        self.assertEqual(nearest.call_count,3)
        baseline.fake_sdk.cr_move_joint.assert_not_called()
        baseline.fake_sdk.cr_move_line.assert_not_called()

    def test_photo_diverging_response_stops_after_first_uncapped_move(self):
        module = baseline.task_module
        self.joints = list(module.PHOTO_JOINT_ANGLES)
        self._patch(module.ibvs, "detect_nearest_hole", side_effect=[(2120.,1080.,.95), (2200.,1080.,.95)])
        self.assertFalse(self.task.coarse_align_at_photo())
        self.assertEqual(len(self.motion_targets), 1)
        _, expected = photo_step([200., 0.], module.COARSE_J,
                                 tolerance=module.COARSE_ALIGN_TOL_PX,
                                 minimum=module.COARSE_GAIN_MIN, maximum=module.COARSE_GAIN_MAX,
                                 scale=module.COARSE_GAIN_SCALE_PX)
        actual = np.asarray(self.motion_targets[0][:2]) - [100, 200]
        np.testing.assert_allclose(actual, expected)
        self.assertGreater(np.linalg.norm(actual), 2.0)

    def test_lost_handoff_blocks_near_view_motion(self):
        module=baseline.task_module
        self.task._photo_cycle_active=True
        self.detect.return_value = None
        self.assertFalse(self.task.move_to_assembly_position([1,2,0]))
        baseline.fake_sdk.cr_move_joint.assert_not_called()

    def test_shared_camera_descent_moves_directly_without_vision(self):
        from unittest.mock import Mock
        module = baseline.task_module
        expected_tcp = tuple(self.tcp[:2] + [module.FINE_APPROACH_Z_MM] + self.tcp[3:])
        self.task.camera_preview = Mock(camera_index=0)
        self.task._tracking = Mock(target_id=8)
        request_detection = self._patch(module.ibvs, "_request_detection")

        self.assertTrue(self.task.approach_fine_alignment())

        motion = baseline.fake_sdk.cr_move_line
        motion.assert_called_once()
        _, params, blocking = motion.call_args.args
        self.assertEqual(blocking, 1)
        self.assertEqual(tuple(params.pose), expected_tcp)
        self.assertEqual(tuple(self.tcp), expected_tcp)
        self.capture.assert_not_called()
        self.detect.assert_not_called()
        request_detection.assert_not_called()
        self.task._tracking.measure.assert_not_called()
        self.assertEqual(self.task._tracking.target_id, 8)

    def test_low_handoff_detection_failure_preserves_high_target_and_blocks_motion(self):
        module = baseline.task_module
        self.task._photo_cycle_active = True
        tracking = module.ibvs.HoleTrackingSession()
        self.task._tracking = tracking
        tracking.target_id = 2
        self._patch(module.ibvs, "detect_hole", new=_DETECT_HOLE)
        request = self._patch(module.ibvs, "_request_detection",
                              return_value={"data": {"max_conf_hole": None}})
        self._patch(module.ibvs, "save_detection_image")
        self.assertFalse(self.task.move_to_assembly_position([1, 2, 0]))
        self.assertEqual(request.call_count, module.ASSEMBLY_MAX_DETECTION_FAILURES)
        self.assertTrue(all(call.args[1].endswith("/api/usb_hole11_detect")
                            for call in request.call_args_list))
        self.assertEqual(tracking.target_id, 2)
        baseline.fake_sdk.cr_move_joint.assert_not_called()

    def test_invalid_count_never_starts_cycle(self):
        execute=self._patch(self.task,"execute_task")
        for count in (0,13,True,1.5):
            self.assertFalse(self.task.execute_ring_task(count))
        execute.assert_not_called()

    def test_both_models_use_detection_for_coarse_and_only_refinement_for_fine(self):
        module = baseline.task_module
        self.task._photo_cycle_active = True
        self._patch(module.ibvs, "FINE_ENABLED", True)
        self._patch(module.ibvs, "detect_hole", new=_DETECT_HOLE)
        self._patch(module.ibvs, "capture_detection_image")
        self._patch(module.ibvs, "save_detection_image")
        self._patch(module.ibvs, "CIRCLE_REFINE_URL", None)
        self.capture.side_effect = lambda prefix="IMG", **kwargs: f"{prefix}.jpg"
        for model in ("usb_hole7", "usb_hole11"):
            with self.subTest(model=model), patch.object(module.ibvs, "YOLO_API_URL",
                                                       f"http://service/api/{model}_detect"):
                tracking = module.ibvs.HoleTrackingSession()
                tracking.target_id = 2
                self.task._tracking = tracking
                with (
                    patch.object(tracking, "measure", side_effect=AssertionError("low view called track")),
                    patch.object(module.ibvs, "_request_detection", return_value={
                        "data": {"max_conf_hole": dict(center_x=1920., center_y=1080., conf=.95)}}) as request,
                    patch.object(module.ibvs.CircleRefinementClient, "measure", return_value=hole()) as circle,
                ):
                    self.assertTrue(self.task.move_to_assembly_position([0., 0., 0.]))
                self.assertEqual([call.args[0] for call in request.call_args_list],
                                 ["HANDOFF.jpg", "IMG.jpg"])
                self.assertTrue(all(call.args[1] == f"http://service/api/{model}_detect"
                                    and call.args[2] == {"conf": .5} for call in request.call_args_list))
                self.assertEqual(circle.call_count, 3)
                self.assertTrue(all(call.args[0] == "FINE.jpg" for call in circle.call_args_list))
                self.assertEqual(tracking.target_id, 2)
                self.assertEqual(tracking.frame_number, 0)
