"""Exercise the recording and upload path without connecting to a device."""

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from circle_center_servo import CircleRefinementClient
from experiment_recording import archive_observation, current_recording, recording_scope, timed_operation
from plot_thesis_runs import main as plot_main
from servo_telemetry import RunTelemetry, run_visualized
from thesis_experiment_data import cohort_summary, continuous_summary, freeze_runs, paired_comparisons, read_events
from yolo_service_api import post_image_file
import test_circle_center_servo as circle_fixture
from test_ibvs_yolo_api import ibvs


class ImagePolicyTests(unittest.TestCase):
    def test_capture_owner_thread_inherits_recording_for_autofocus(self):
        import test_robot_esd_visual_assembly as baseline
        module = baseline.task_module
        frame = np.zeros((24, 32, 3), np.uint8)
        camera = Mock(set=Mock(return_value=True))
        camera.read.side_effect = lambda: (time.sleep(.002) or True, frame)
        preview = module.CameraPreview()
        def focus(*args, **kwargs):
            archive_observation(frame, "autofocus")
            return dict(status="stable", score=100)
        with tempfile.TemporaryDirectory() as directory:
            run = RunTelemetry(directory)
            with recording_scope(run, "raw"), patch.object(preview, "_open_capture", return_value=camera), \
                    patch.object(preview, "_display"), patch.multiple(module.ibvs, CAM_WIDTH=32, CAM_HEIGHT=24), \
                    patch("camera_autofocus.focus_capture", side_effect=focus):
                try:
                    self.assertTrue(preview.start())
                    self.assertEqual(preview.autofocus({"timeout_s": 1})["status"], "stable")
                finally:
                    preview.release()
            run.close()
            self.assertEqual(len(list((run.directory / "images").glob("*.png"))), 1)
            capture = next(event for event in read_events(run.audit_path) if event.get("event") == "capture")
            self.assertEqual(capture["details"]["role"], "autofocus")

    def test_sampled_frames_and_failed_operations_are_indexed_for_each_image_policy(self):
        for mode in ("all", "raw", "none"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                run = RunTelemetry(directory)
                with recording_scope(run, mode) as context:
                    archive_observation(np.zeros((16, 24, 3), np.uint8), "focus_score", focus=140)
                    context.store_roi(context.latest[0], b"encoded ROI", [0, 0, 8, 8])
                    with self.assertRaises(RuntimeError), timed_operation("sdk_motion", command="joint"):
                        raise RuntimeError("simulated SDK failure")
                run.close("failed")
                manifest = json.loads((run.directory / "artifacts.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["event_counts"]["capture"], 1)
                self.assertEqual(len(manifest["files"]), 0 if mode == "none" else 2)
                roi = next(event for event in read_events(run.audit_path) if event.get("event") == "image_roi")
                self.assertEqual(roi["details"]["bytes"], len(b"encoded ROI"))
                self.assertEqual(roi["details"]["artifact"] is None, mode == "none")
                end = next(event for event in read_events(run.audit_path) if event.get("event") == "operation_end")
                self.assertEqual(end["details"]["error_type"], "RuntimeError")
                self.assertGreaterEqual(end["details"]["duration_ms"], 0)

    def test_focus_score_samples_follow_image_policy(self):
        from assembly_learning.focus import _FocusSearch, FocusSettings
        for mode in ("raw", "none"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                run = RunTelemetry(directory)
                camera = Mock()
                camera.focus_samples.return_value = [np.zeros((16, 24, 3), np.uint8)] * 3
                search = _FocusSearch(camera, Mock(), FocusSettings(settle_s=0, samples=3), Mock())
                with recording_scope(run, mode):
                    search.measure([140], [(slice(0, 16), slice(0, 24))], {}, "coarse")
                run.close()
                events = read_events(run.audit_path)
                self.assertEqual(sum(event.get("event") == "capture" for event in events), 3)
                self.assertEqual(len(list((run.directory / "images").glob("*.png"))), 3 if mode == "raw" else 0)

    def test_cli_no_images_uses_same_upload_bytes_and_keeps_numeric_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = np.arange(24 * 16 * 3, dtype=np.uint8).reshape((16, 24, 3))
            jpeg = cv2.imencode(".jpg", frame)[1].tobytes()

            def callback(telemetry):
                context = current_recording()
                path = Path(context.store_frame(frame, root / "frame.jpg", role="fine"))
                self.assertFalse(path.exists())
                self.assertIsNone(context.reference(path))
                self.assertIs(context.matching_frame(path)[1], frame)
                with patch("yolo_service_api.post_image") as upload:
                    post_image_file("http://localhost/detect", path, params={}, timeout=1)
                self.assertEqual(upload.call_args.args[2], jpeg)
                telemetry.record("vision", iteration=1, error_norm_px=2.)
                return 0

            manifest = root / "trial.json"
            manifest.write_text('{"method_id":"dp","placement_id":"p1","extra":{"foo":4}}', encoding="utf-8")
            with patch.object(RunTelemetry, "launch_viewer") as viewer:
                run_visualized(callback, {}, ["--no-save-images", "--no-save-plots", "--no-live-plots",
                                              "--trial-role", "test",
                                              "--experiment-manifest", str(manifest), "--output-dir", directory])
                viewer.assert_not_called()
            self.assertIsNone(current_recording())
            run = next(path for path in root.iterdir() if path.is_dir())
            self.assertFalse((run / "images").exists())
            events = read_events(run / "telemetry.log")
            capture = next(event for event in events if event.get("event") == "capture")["details"]
            self.assertIsNone(capture["artifact"])
            self.assertIn("2.0", (run / "samples.csv").read_text(encoding="utf-8"))
            metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["experiment"]["extra"], {"foo": 4})
            self.assertEqual(metadata["experiment"]["trial_role"], "test")

    def test_raw_images_are_portable_and_exact_upload_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            run = RunTelemetry(directory)
            try:
                with recording_scope(run, "raw") as context:
                    image = np.zeros((16, 24, 3), dtype=np.uint8)
                    path = Path(context.store_frame(image, "孔位.png", role="test"))
                    crop = cv2.imencode(".jpg", image[:8, :8])[1].tobytes()
                    artifact = context.store_roi(path, crop, [0, 0, 8, 8])
                    self.assertEqual(context.reference(path), "images/孔位.png")
                    self.assertEqual(path.read_bytes(), context.matching_frame(path)[2])
                    self.assertEqual((run.directory / artifact).read_bytes(), crop)
                    self.assertIsNotNone(context.matching_frame(path))
            finally:
                run.close()

    def test_detection_and_circle_use_same_capture_for_all_image_modes(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        fit = circle_fixture.payload(circle_fixture.hole(center=(160., 120.), detection=(160., 120.)))
        fit["data"]["image_size"] = {"width": 320, "height": 240}
        detection = {"code": 200, "data": {"max_conf_hole": {"center_x": 160., "center_y": 120., "conf": .95}}}
        for mode in ("all", "raw", "none"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                run = RunTelemetry(directory)
                camera = Mock()
                camera.read.return_value = True, frame
                audit = Mock()
                try:
                    with recording_scope(run, mode), patch.multiple(ibvs, cap=camera, CAM_WIDTH=320, CAM_HEIGHT=240), \
                            patch("yolo_service_api.requests.post", side_effect=[
                                circle_fixture.CircleClientTests.response(body=detection),
                                circle_fixture.CircleClientTests.response(body=fit)]) as http:
                        raw = Path(ibvs.capture_one_image(prefix="FINE", autofocus=False))
                        self.assertEqual(ibvs.detect_hole(raw), (160., 120., .95))
                        client = CircleRefinementClient(ibvs.refinement_url(ibvs.YOLO_API_URL),
                                                        (320, 240), record=audit,
                                                        read_image=ibvs.read_captured_image)
                        self.assertEqual(client.measure(raw, [160., 120.])["center"], {"x": 160., "y": 120.})
                    uploads = [call.kwargs["files"]["file"][1] for call in http.call_args_list]
                    self.assertEqual(uploads[0], uploads[1])
                    self.assertEqual(raw.exists(), mode != "none")
                    for suffix in ("_circle.jpg", "_detected.jpg"):
                        self.assertEqual(raw.with_name(raw.stem + suffix).exists(), mode == "all")
                    event = next(call.kwargs for call in audit.call_args_list if call.args[0] == "circle_response")
                    self.assertEqual(event["image"], f"images/{raw.name}" if mode != "none" else None)
                    self.assertEqual(event["capture_id"], raw.stem)
                finally:
                    run.close()


class PlotSnapshotTests(unittest.TestCase):
    def test_pairing_counts_tasks_and_resamples_declared_blocks(self):
        runs = []
        for pair in range(4):
            for method, elapsed in (("before", 10 + pair), ("after", 7 + pair)):
                runs.append(dict(run_id=f"{pair}-{method}", group=["hardware", "cover", method, "normal"],
                                 experiment={"paired_initial_id": str(pair), "block_id": f"b{pair // 2}"},
                                 elapsed_s=elapsed, outcome="reported_success", inspection=[]))
        comparison = paired_comparisons(runs, seed=17, resamples=100)[0]
        self.assertEqual(comparison["difference"]["n"], 4)
        self.assertEqual(comparison["independent_blocks"], 2)
        self.assertEqual(comparison["difference"]["median"], 3)  # sorted methods, before minus after
        self.assertEqual(comparison["median_difference_95"], [3, 3])
        self.assertEqual(paired_comparisons(runs, seed=17, resamples=100)[0], comparison)
        duplicate = {**runs[0], "run_id": "duplicate"}
        reduced = paired_comparisons([*runs, duplicate], seed=17, resamples=100)[0]
        self.assertEqual(reduced["difference"]["n"], 3)
        self.assertEqual(reduced["ambiguous_or_unmatched_pairs"], 1)
        summary = continuous_summary([1, 2, 3, 4])
        self.assertEqual((summary["median"], summary["q1"], summary["q3"], summary["iqr"]), (2.5, 1.75, 3.25, 1.5))

    def test_snapshot_retains_failures_and_replays_without_original_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with tempfile.TemporaryDirectory() as raw:
                paths, ids = [], []
                for index, outcome in enumerate(("reported_success", "failed")):
                    run = RunTelemetry(raw, label="dp", source="simulation", experiment={
                        "workpiece_type": "cover", "method_id": "dp", "condition_id": "normal",
                        "placement_id": f"placement-{index}"})
                    run.set_phase("servo_align")
                    run.record("vision", iteration=1, error_u_px=2., error_v_px=1., error_norm_px=2.24)
                    if outcome == "failed":
                        run.record("detection_failed", iteration=2)
                    run.record_experiment("vision_request", route="/detect", request_and_parse_ms=10., http_status=200)
                    run.close(outcome)
                    paths.append(run.directory)
                    ids.append(run.directory.name)
                inspection = Path(raw) / "inspection.csv"
                inspection.write_text(f"run_id,hole_index,quality_pass,xy_error_mm\n{ids[0]},,true,0.2\n"
                                      f"{ids[1]},1,false,0.8\n", encoding="utf-8")
                data = freeze_runs(paths, inspection)
                stats = cohort_summary(data["runs"])[0]
                self.assertEqual(stats["program_completion"]["n"], 2)
                self.assertIsNotNone(stats["program_completion"]["wilson_95"])
                self.assertEqual(stats["independent_quality"]["n"], 1)
                self.assertEqual(stats["hole_independent_quality"]["n"], 1)
                plot_main([*map(str, paths), "--inspection", str(inspection), "--detail-run", ids[0],
                           "--output", str(root / "original")])
            plot_main(["--replay", str(root / "original" / "plot_data.json"), "--output", str(root / "replay")])
            for name in ("plot_data.json", "statistics.json"):
                self.assertEqual((root / "original" / name).read_bytes(), (root / "replay" / name).read_bytes())
            self.assertEqual((root / "original" / "trial_registry.csv").read_bytes(),
                             (root / "replay" / "trial_registry.csv").read_bytes())
            self.assertTrue((root / "original" / "code" / "plot_thesis_runs.py").exists())
            for name in ("convergence.png", "convergence.pdf", "convergence.svg"):
                self.assertEqual((root / "original" / "run_001" / name).read_bytes(),
                                 (root / "replay" / "run_001" / name).read_bytes())


if __name__ == "__main__":
    unittest.main()
