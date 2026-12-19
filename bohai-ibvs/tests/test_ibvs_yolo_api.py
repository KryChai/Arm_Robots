"""验证 YOLO 上传协议和失败处理，不连接相机、机器人或真实检测服务。"""

import contextlib
from datetime import datetime
from email.parser import BytesParser
from email.policy import default
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
import requests


# 隔离加载检测模块，避免加载真实机械臂 SDK 或干扰其他测试的 SDK mock。
spec = importlib.util.spec_from_file_location(
    "ibvs_detection_under_test", Path(__file__).resolve().parents[1] / "IBVS_align_offset.py"
)
ibvs = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"cgxiapi": types.ModuleType("cgxiapi")}):
    spec.loader.exec_module(ibvs)
    import USB_IBVS_Core as usb_ibvs


class DetectionClientTests(unittest.TestCase):
    def setUp(self):
        stdout = contextlib.redirect_stdout(io.StringIO())
        stdout.__enter__()
        self.addCleanup(stdout.__exit__, None, None, None)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.image_path = self.directory / "hole.jpg"
        self.frame = np.zeros((16, 16, 3), dtype=np.uint8)
        self.assertTrue(ibvs.cv2.imwrite(str(self.image_path), self.frame))

    @staticmethod
    def response(status=200, payload=None, text=None):
        response = requests.Response()
        response.status_code = status
        response.encoding = "utf-8"
        response._content = (text if text is not None else json.dumps(payload)).encode("utf-8")
        return response

    def success_response(self):
        return self.response(payload={
            "code": 200,
            "data": {"max_conf_hole": {"center_x": 1200.5, "center_y": 700.25, "conf": 0.9}},
        })

    def test_low_view_detection_retains_task_identity_and_bbox_without_tracking_request(self):
        for model in ("usb_hole7", "usb_hole11"):
            with self.subTest(model=model), patch.object(ibvs, "YOLO_API_URL",
                                                       f"http://service/api/{model}_detect"):
                detector = ibvs.SingleHoleDetection(8)
                payload = {"data": {"max_conf_hole": dict(
                    center_x=8., center_y=8., conf=.95, x1=5., y1=5., x2=11., y2=11.)}}
                with (
                    patch.object(ibvs, "_request_detection", side_effect=[payload, {"data": {"max_conf_hole": None}}]) as request,
                    patch.object(ibvs, "save_detection_image"),
                ):
                    self.assertEqual(detector.measure(self.image_path), (8., 8., .95))
                    self.assertEqual(detector.last_measurement_bbox, (5., 5., 11., 11.))
                    self.assertTrue(detector.last_measurement_direct)
                    self.assertIsNone(detector.last_measurement_backend_id)
                    self.assertIsNone(detector.measure(self.image_path))
                    self.assertFalse(detector.last_measurement_direct)
                    self.assertIsNone(detector.last_measurement_bbox)
                self.assertEqual(detector.target_id, 8)
                self.assertEqual(detector.frame_number, 2)
                self.assertTrue(all(call.args[1] == f"http://service/api/{model}_detect"
                                    and call.args[2] == {"conf": .5} for call in request.call_args_list))

    def test_upload_uses_required_file_field_and_correct_mime_on_wire(self):
        for suffix, expected_mime in ((".jpg", "image/jpeg"), (".bmp", "image/bmp")):
            with self.subTest(suffix=suffix):
                image_path = self.directory / f"hole{suffix}"
                self.assertTrue(ibvs.cv2.imwrite(str(image_path), self.frame))
                actual_bytes = image_path.read_bytes()
                uploaded_files = []

                def post(url, **kwargs):
                    self.assertEqual(kwargs["params"], {"conf": ibvs.CONF_THRESH})
                    self.assertNotIn("headers", kwargs)  # requests 自动生成 multipart boundary。
                    uploaded_files.append(kwargs["files"]["file"][1])
                    request = requests.Request("POST", url, **kwargs_without_timeout(kwargs)).prepare()
                    mime_headers = (
                        f"Content-Type: {request.headers['Content-Type']}\r\n"
                        "MIME-Version: 1.0\r\n\r\n"
                    ).encode("ascii")
                    message = BytesParser(policy=default).parsebytes(mime_headers + request.body)
                    parts = list(message.iter_parts())
                    self.assertEqual(len(parts), 1)
                    self.assertEqual(parts[0].get_param("name", header="Content-Disposition"), "file")
                    self.assertEqual(parts[0].get_filename(), image_path.name)
                    self.assertEqual(parts[0].get_content_type(), expected_mime)
                    self.assertEqual(parts[0].get_payload(decode=True), actual_bytes)
                    return self.success_response()

                with patch.object(ibvs.requests, "post", side_effect=post):
                    self.assertEqual(ibvs.detect_hole(image_path), (1200.5, 700.25, 0.9))
                self.assertTrue(uploaded_files[0].closed)

    def test_standalone_usb_uses_graduate_backend_upload_contract(self):
        url = "http://service:8001/api/usb_hole7_detect"
        image_path = self.directory / "hole.bmp"
        self.assertTrue(ibvs.cv2.imwrite(str(image_path), self.frame))
        result = self.response(payload={"code": 200, "task": "detect_best_hole7", "data": {
            "max_conf_hole": {"center_x": 9.0, "center_y": 8.0, "conf": .94},
        }})
        with patch.object(usb_ibvs.requests, "post", return_value=result) as post:
            self.assertEqual(usb_ibvs.detect_hole(image_path, url), (9.0, 8.0, .94))
        self.assertEqual(post.call_args.args[0], url)
        self.assertEqual(post.call_args.kwargs["params"], {"conf": .5})
        files = post.call_args.kwargs["files"]
        self.assertEqual(list(files), ["file"])
        self.assertEqual((files["file"][0], files["file"][2]), ("hole.bmp", "image/bmp"))

    def test_detection_rejects_response_from_another_model(self):
        result = self.response(payload={"code": 200, "task": "detect_best_hole7", "data": {
            "max_conf_hole": {"center_x": 9.0, "center_y": 8.0, "conf": .94},
        }})
        with patch.object(ibvs.requests, "post", return_value=result):
            with self.assertRaisesRegex(ibvs.DetectionAPIError, "detect_best_hole11"):
                ibvs.detect_hole(self.image_path)

    def test_configured_model_is_shared_across_tracking_and_recovery(self):
        url = "http://service:8001/api/usb_hole7_detect"
        with patch.multiple(ibvs, YOLO_API_URL=ibvs.YOLO_API_URL, FINE_SETTINGS=ibvs.FINE_SETTINGS,
                            FINE_ENABLED=ibvs.FINE_ENABLED, CIRCLE_REFINE_URL=None,
                            CIRCLE_PLOTS_ENABLED=ibvs.CIRCLE_PLOTS_ENABLED):
            ibvs.configure_alignment(["--yolo-api-url", url])
            session = ibvs.HoleTrackingSession()
            self.assertEqual(session.detection_url, url)
            self.assertEqual(session.url, "http://service:8001/api/usb_hole7_track")
            self.assertEqual(session.refine_url, "http://service:8001/api/usb_hole7_circle_refine")

    def test_422_preserves_missing_field_details_and_raises_without_retry(self):
        response = self.response(422, {"detail": [
            {"type": "missing", "loc": ["body", "file"], "msg": "Field required"}
        ]})
        with patch.object(ibvs.requests, "post", return_value=response) as post:
            with self.assertRaises(ibvs.DetectionAPIError) as error:
                ibvs.detect_hole(self.image_path)
        self.assertIn("422", str(error.exception))
        self.assertIn('"body", "file"', str(error.exception))
        self.assertIn("Field required", str(error.exception))
        post.assert_called_once()

    def test_no_hole_is_a_retryable_detection_failure(self):
        response = self.response(payload={"code": 200, "data": {"max_conf_hole": None}})
        with patch.object(ibvs.requests, "post", return_value=response), \
                patch.object(ibvs.cv2, "putText", wraps=ibvs.cv2.putText) as draw_text:
            self.assertIsNone(ibvs.detect_hole(self.image_path))
        self.assertTrue((self.directory / "hole_detected.jpg").is_file())
        self.assertIn("No hole detected", [call.args[1] for call in draw_text.call_args_list])

    def test_track_upload_selects_nearest_then_keeps_id_until_completed(self):
        def tracked(hole_id, x, conf, missing=False):
            return dict(hole_id=hole_id, center_x=x, center_y=8, conf=conf, missing=missing)

        nearest = tracked(7, 9, 0.2)
        other = tracked(3, 2, 0.98)
        missing = tracked(6, 8, 0.94, missing=True)
        closer = tracked(3, 8, 0.98)
        frames = [[other, nearest, missing], [closer, {**nearest, "missing": True}],
                  [closer, nearest], [other, nearest]]
        record = Mock()
        tracking = ibvs.HoleTrackingSession(record=record)

        def post(url, *, params, files, timeout):
            self.assertTrue(url.endswith("/api/usb_hole11_track"))
            self.assertEqual(params, {"conf": ibvs.CONF_THRESH, "session_id": tracking.session_id})
            self.assertEqual(timeout, 3)
            self.assertEqual(set(files), {"file"})
            name, stream, mime = files["file"]
            self.assertEqual((name, mime), ("hole.jpg", "image/jpeg"))
            self.assertEqual(stream.read(), self.image_path.read_bytes())
            return self.response(payload={"code": 200, "data": {"holes": frames.pop(0), "circle": None}})

        with patch.multiple(ibvs, CAM_WIDTH=16, CAM_HEIGHT=16), \
                patch.object(ibvs.requests, "post", side_effect=post), \
                patch.object(ibvs.cv2, "putText", wraps=ibvs.cv2.putText) as draw_text, \
                patch.object(ibvs, "cap", Mock()) as camera:
            self.assertEqual(tracking.measure(self.image_path, select_nearest=True), (9, 8, 0.2))
            self.assertEqual(tracking.target_id, 7)
            self.assertEqual(set(camera.update_detection.call_args.args[3]), {3, 7})
            self.assertIsNone(tracking.measure(self.image_path, select_nearest=True))
            self.assertEqual(tracking.target_id, 7)
            self.assertEqual(set(camera.update_detection.call_args.args[3]), {3})
            self.assertEqual(tracking.measure(self.image_path), (9, 8, 0.2))
            tracking.complete_target()
            self.assertEqual(tracking.measure(self.image_path, select_nearest=True), (2, 8, 0.98))
            self.assertEqual(tracking.target_id, 3)
            self.assertEqual(set(camera.update_detection.call_args.args[3]), {3})
        annotations = [call.args[1] for call in draw_text.call_args_list]
        self.assertIn("#7 TARGET 1.0 px", annotations)
        self.assertIn("#7 LAST SEEN", annotations)
        self.assertIn("Track 2 | Target #7 | TARGET MISSING", annotations)
        rows = [call.kwargs for call in record.call_args_list]
        self.assertEqual([row["tracking_status"] for row in rows],
                         ["locked", "target_missing", "tracked", "locked"])
        self.assertEqual([row["target_hole_id"] for row in rows], [7, 7, 7, 3])
        self.assertEqual([row["tracking_frame"] for row in rows], [1, 2, 3, 4])
        self.assertEqual(rows[1]["tracking_holes"][1]["status"], "missing")
        self.assertEqual(rows[-1]["tracking_holes"][1]["status"], "completed")
        self.assertFalse(frames)
        self.assertNotEqual(tracking.session_id, ibvs.HoleTrackingSession().session_id)

    def test_image_verified_roi_recovers_original_id_instead_of_other_visible_hole(self):
        frame = np.zeros((600, 800, 3), dtype=np.uint8)
        original = dict(hole_id=8, center_x=400, center_y=300, conf=.9, missing=False)
        other = {**original, "hole_id": 14, "center_x": 100}
        roi = dict(center_x=250, center_y=250, conf=.91, x1=230, y1=230, x2=270, y2=270)
        for roi_x, expected in ((250, (450, 300, .91)), (2, None)):
            with self.subTest(roi_x=roi_x):
                record = Mock()
                tracking = ibvs.HoleTrackingSession(record=record)
                replies = [self.response(payload={"code":200,"data":{"holes":[original]}}),
                           self.response(payload={"code":200,"data":{"holes":[other]}}),
                           self.response(payload={"code":200,"data":{"max_conf_hole":{**roi,"center_x":roi_x}}})]
                with patch.multiple(ibvs, CAM_WIDTH=800, CAM_HEIGHT=600), \
                        patch.object(ibvs, "read_captured_image", return_value=frame), \
                        patch.object(ibvs, "save_detection_image"), \
                        patch("hole_reacquisition.locate_same_hole", return_value=np.array([450,300])), \
                        patch.object(ibvs.requests, "post", side_effect=replies) as post:
                    self.assertEqual(tracking.measure(self.image_path, select_nearest=True, recover=True), (400,300,.9))
                    self.assertEqual(tracking.measure(self.image_path, recover=True), expected)
                self.assertEqual(tracking.target_id, 8)
                self.assertTrue(post.call_args.args[0].endswith("_detect"))
                details = record.call_args.kwargs
                if expected is not None:
                    self.assertIn("image_verified_roi_detection", details["message"])
                    recovered = next(item for item in details["tracking_holes"] if item["hole_id"] == 8)
                    self.assertEqual(recovered["source"], "image_verified_roi_detection")
                else:
                    self.assertEqual(details["tracking_status"], "target_missing")
                tracking.complete_target()
                self.assertIsNone(tracking._recovery_frame)

    def test_roi_recovery_expands_context_after_empty_detection_and_preserves_coordinates(self):
        frame = np.zeros((600,800,3),dtype=np.uint8)
        tracking = ibvs.HoleTrackingSession()
        tracking.target_id = tracking._recovery_id = 8
        tracking._recovery_frame = frame
        tracking._recovery_hole = (400,300,.9)
        empty = self.response(payload={"code":200,"data":{"max_conf_hole":None}})
        # Second ROI starts at (50,0); its local (400,300) is original (450,300).
        valid = self.response(payload={"code":200,"data":{"max_conf_hole":{
            "center_x":400,"center_y":300,"conf":.92,"x1":380,"y1":280,"x2":420,"y2":320}}})
        with patch("hole_reacquisition.locate_same_hole",return_value=np.array([450,300])), \
                patch.object(ibvs.requests,"post",side_effect=[empty,valid]) as post:
            hole,bbox = tracking._recover_target(frame)
        self.assertEqual(hole,(450,300,.92))
        self.assertEqual(bbox,(430,280,470,320))
        self.assertEqual(post.call_count,2)
        with patch("hole_reacquisition.locate_same_hole",return_value=np.array([450,300])), \
                patch.object(ibvs.requests,"post",return_value=empty) as post:
            self.assertIsNone(tracking._recover_target(frame))
        self.assertEqual(post.call_count,3)
        with patch("hole_reacquisition.locate_same_hole",return_value=np.array([450,300])), \
                patch.object(ibvs.requests,"post",side_effect=requests.Timeout()) as post:
            self.assertIsNone(tracking._recover_target(frame))
        post.assert_called_once()

    def test_verified_backend_alias_is_reused_deduplicated_and_excluded_after_completion(self):
        frame = np.zeros((600, 800, 3), dtype=np.uint8)
        def item(key, x, conf=.94):
            return dict(hole_id=key, center_x=x, center_y=300, conf=conf, missing=False)
        frames = [[item(8,400)], [item(35,450)], [item(35,455),item(8,455,.8)]]
        tracking = ibvs.HoleTrackingSession()
        with patch.multiple(ibvs, CAM_WIDTH=800, CAM_HEIGHT=600), \
                patch.object(ibvs, "read_captured_image", return_value=frame), \
                patch.object(ibvs, "save_detection_image"), \
                patch("hole_reacquisition.locate_same_hole", return_value=np.array([450,300])) as locate, \
                patch.object(ibvs.requests, "post", side_effect=[
                    self.response(payload={"code":200,"data":{"holes":holes}}) for holes in frames]) as post:
            for index in range(3):
                self.assertIsNotNone(tracking.measure(self.image_path, select_nearest=True, recover=True))
                self.assertEqual(tracking.target_id, 8)
            self.assertEqual(post.call_count, 3)  # No extra ROI detection for a verified visible candidate.
            locate.assert_called_once()
        self.assertEqual(tracking._backend_aliases, {35:8})
        observed, visible = tracking._parse_holes({"holes":frames[-1]},800,600)
        self.assertEqual(len(observed),1)
        self.assertEqual(visible[8][0],(455,300,.94))
        tracking.complete_target()
        observed, visible = tracking._parse_holes({"holes":[item(35,455),item(9,500)]},800,600)
        self.assertNotIn(8,visible)
        self.assertEqual(observed[0]["status"],"completed")
        self.assertIn(9,visible)

    def test_track_logs_failed_capture_request_and_rejected_position(self):
        record = Mock()
        tracking = ibvs.HoleTrackingSession(record=record)
        tracking.target_id = 3
        visible = dict(hole_id=3, center_x=12, center_y=8, conf=.95, missing=False)
        with patch.multiple(ibvs, CAM_WIDTH=16, CAM_HEIGHT=16), \
                patch.object(ibvs.requests, "post", side_effect=[requests.Timeout(), self.response(payload={
                    "code": 200, "data": {"holes": [visible]}})]) as post:
            self.assertIsNone(tracking.measure(None))
            post.assert_not_called()
            self.assertIsNone(tracking.measure(self.image_path))
            self.assertIsNone(tracking.measure(self.image_path, target_hint=(8, 8), association_px=2))
        rows = [call.kwargs for call in record.call_args_list]
        self.assertEqual([row["tracking_status"] for row in rows],
                         ["capture_failed", "request_failed", "position_rejected"])
        self.assertEqual(rows[-1]["target_hole_id"], 3)
        self.assertEqual(rows[-1]["tracking_holes"][0]["distance_px"], 4)

    def test_hole7_session_uses_matching_tracking_nearest_and_refinement_endpoints(self):
        base = "http://service:8001/api/usb_hole7"
        hole = dict(center_x=8, center_y=8, conf=.9)
        tracked = {**hole, "hole_id": 2, "missing": False, "angle_deg": 90.0}
        responses = [
            self.response(payload={"code": 200, "task": "usb_hole7_track", "data": {"holes": [tracked]}}),
            self.response(payload={"code": 200, "task": "usb_hole7_nearest_hole", "data": {"hole": hole}}),
        ]
        with patch.multiple(ibvs, YOLO_API_URL=f"{base}_detect", CIRCLE_REFINE_URL=None,
                            FINE_ENABLED=True, CAM_WIDTH=16, CAM_HEIGHT=16), \
                patch.object(ibvs.requests, "post", side_effect=responses) as post:
            tracking = ibvs.HoleTrackingSession()
            self.assertEqual(tracking.measure(self.image_path, select_nearest=True), (8, 8, .9))
            self.assertEqual(tracking.target_id, 2)
            self.assertEqual(ibvs.detect_nearest_hole(self.image_path), (8, 8, .9))
            self.assertEqual(tracking.refine_url, f"{base}_circle_refine")
            self.assertEqual([call.args[0] for call in post.call_args_list],
                             [f"{base}_track", f"{base}_nearest_hole"])
            self.assertEqual(post.call_args_list[0].kwargs["params"]["session_id"], tracking.session_id)
            with patch.object(ibvs, "CIRCLE_REFINE_URL", "http://service:8001/api/usb_hole11_circle_refine"), \
                    self.assertRaisesRegex(ValueError, "型号一致"):
                ibvs.HoleTrackingSession()

    def test_track_rejects_malformed_identity_and_preserves_retryable_empty_frame(self):
        tracking = ibvs.HoleTrackingSession()
        valid = dict(hole_id=2, center_x=8, center_y=8, conf=0.9, missing=False)
        with patch.multiple(ibvs, CAM_WIDTH=16, CAM_HEIGHT=16), \
                patch.object(ibvs.requests, "post") as post:
            for holes in ({}, [None], [{**valid, "hole_id": True}], [valid, valid],
                          [{**valid, "missing": 0}]):
                with self.subTest(holes=holes):
                    post.return_value = self.response(payload={"code": 200, "data": {"holes": holes}})
                    with self.assertRaises(ibvs.DetectionAPIError):
                        tracking.measure(self.image_path, select_nearest=True)
            post.return_value = self.response(payload={"code": 200, "data": {"holes": []}})
            self.assertIsNone(tracking.measure(self.image_path, select_nearest=True))
        self.assertIsNone(tracking.target_id)

    def test_detection_marks_matching_image_and_preserves_original_upload(self):
        self.frame = np.zeros((600, 1000, 3), dtype=np.uint8)
        self.assertTrue(ibvs.cv2.imwrite(str(self.image_path), self.frame))
        original_bytes = self.image_path.read_bytes()
        hole = {"center_x": 700.25, "center_y": 380.5, "conf": 0.937}
        response = self.response(payload={"code": 200, "data": {"max_conf_hole": hole}})

        def post(url, **kwargs):
            self.assertEqual(kwargs["files"]["file"][1].read(), original_bytes)
            return response

        with patch.object(ibvs.requests, "post", side_effect=post), \
                patch.object(ibvs.cv2, "putText", wraps=ibvs.cv2.putText) as draw_text:
            self.assertEqual(ibvs.detect_hole(self.image_path), (700.25, 380.5, 0.937))

        self.assertEqual(self.image_path.read_bytes(), original_bytes)
        annotated = ibvs.cv2.imread(str(self.directory / "hole_detected.jpg"))
        self.assertEqual(annotated.shape, self.frame.shape)
        # 目标孔心附近应有绿色标记，图像中心附近应有中心标记。
        blue, green, red = map(int, annotated[380, 700])
        self.assertGreater(green, max(blue, red) + 80)
        self.assertTrue(np.any(annotated[280:321, 480:521]))
        labels = [call.args[1] for call in draw_text.call_args_list]
        self.assertIn("Hole: u=700.25, v=380.50", labels)
        self.assertIn("Confidence: 0.937", labels)
        self.assertTrue(any("du=+200.25, dv=+80.50" in label for label in labels))

    def test_annotation_write_failure_preserves_detection_result_and_original(self):
        original_bytes = self.image_path.read_bytes()
        with patch.object(ibvs.requests, "post", return_value=self.success_response()), \
                patch.object(ibvs.cv2, "imwrite", return_value=False):
            self.assertEqual(ibvs.detect_hole(self.image_path), (1200.5, 700.25, 0.9))
        self.assertEqual(self.image_path.read_bytes(), original_bytes)
        self.assertFalse((self.directory / "hole_detected.jpg").exists())

    def test_bbox_is_saved_and_published_to_preview_without_changing_control_result(self):
        frame = np.zeros((600, 1000, 3), dtype=np.uint8)
        self.assertTrue(ibvs.cv2.imwrite(str(self.image_path), frame))
        original_bytes = self.image_path.read_bytes()
        hole = {"center_x": 700, "center_y": 380, "conf": .9,
                "x1": 650, "y1": 330, "x2": 750, "y2": 430}
        response = self.response(payload={"code": 200, "data": {"max_conf_hole": hole}})
        preview = Mock()
        with patch.object(ibvs, "cap", preview), \
                patch.object(ibvs.requests, "post", return_value=response):
            self.assertEqual(ibvs.detect_hole(self.image_path), (700, 380, .9))
        self.assertEqual(preview.update_detection.call_args_list[0].args, (None, None, None, None))
        self.assertEqual(preview.update_detection.call_args_list[-1].args,
                         ((700, 380, .9), (650, 330, 750, 430), (1000, 600),
                          (((700, 380, .9), (650, 330, 750, 430)),)))
        annotated = ibvs.cv2.imread(str(self.directory / "hole_detected.jpg"))
        self.assertGreater(int(annotated[330, 680, 1]), 180)
        self.assertEqual(self.image_path.read_bytes(), original_bytes)

    def test_missing_or_invalid_bbox_keeps_valid_hole_center(self):
        for bbox in ({}, {"x1": 1}, {"x1": "bad", "y1": 1, "x2": 3, "y2": 4},
                     {"x1": float("nan"), "y1": 1, "x2": 3, "y2": 4},
                     {"x1": 4, "y1": 1, "x2": 3, "y2": 4}):
            with self.subTest(bbox=bbox):
                hole = {"center_x": 8, "center_y": 8, "conf": .9, **bbox}
                response = self.response(payload={"code": 200, "data": {"max_conf_hole": hole}})
                with patch.object(ibvs.requests, "post", return_value=response), \
                        patch.object(ibvs.cv2, "rectangle") as rectangle:
                    self.assertEqual(ibvs.detect_hole(self.image_path), (8, 8, .9))
                rectangle.assert_not_called()

    def test_all_holes_are_published_while_highest_confidence_still_controls(self):
        frame = np.zeros((600, 1000, 3), dtype=np.uint8)
        self.assertTrue(ibvs.cv2.imwrite(str(self.image_path), frame))
        original = self.image_path.read_bytes()
        holes = [{"center_x": 200, "center_y": 400, "conf": .7,
                  "x1": 170, "y1": 370, "x2": 230, "y2": 430},
                 {"center_x": 700, "center_y": 380, "conf": .95,
                  "x1": 670, "y1": 350, "x2": 730, "y2": 410}]
        # 圆拟合失败不妨碍逐孔显示和原有的单孔对准。
        response = self.response(payload={"code": 200, "data": {
            "all_holes": holes, "fit_circle": None, "fit_quality": {"valid": False}}})
        preview = Mock()
        with patch.object(ibvs, "cap", preview), \
                patch.object(ibvs.requests, "post", return_value=response) as post, \
                patch.object(ibvs.cv2, "line", wraps=ibvs.cv2.line) as line:
            self.assertEqual(ibvs.detect_hole(self.image_path), (700, 380, .95))
        self.assertTrue(post.call_args.args[0].endswith('/api/usb_hole11_detect'))
        observed = preview.update_detection.call_args.args[3]
        self.assertEqual(len(observed), 2)
        self.assertEqual([entry[0][:2] for entry in observed], [(200, 400), (700, 380)])
        self.assertEqual([(call.args[1], call.args[2]) for call in line.call_args_list],
                         [((500, 300), (200, 400)), ((500, 300), (700, 380))])
        annotated = ibvs.cv2.imread(str(self.directory / "hole_detected.jpg"))
        self.assertGreater(int(annotated[350, 350, 1]), 180)
        self.assertEqual(self.image_path.read_bytes(), original)

    def test_empty_all_holes_is_detection_failure_and_malformed_lists_are_protocol_errors(self):
        response = self.response(payload={"code": 200, "data": {"all_holes": []}})
        with patch.object(ibvs.requests, "post", return_value=response):
            self.assertIsNone(ibvs.detect_hole(self.image_path))
        for value in (None, {}, [None], [{"center_x": 1, "center_y": 2, "conf": float("inf")}],
                      [{"center_x": "bad", "center_y": 2, "conf": .9}]):
            with self.subTest(value=value):
                response = self.response(payload={"code": 200, "data": {"all_holes": value}})
                with patch.object(ibvs.requests, "post", return_value=response):
                    with self.assertRaises(ibvs.DetectionAPIError):
                        ibvs.detect_hole(self.image_path)

    def test_nearest_endpoint_requires_its_own_result_key(self):
        response=self.response(payload={"code":200,"data":{"hole":{"center_x":8,"center_y":8,"conf":.9}}})
        with patch.object(ibvs.requests,"post",return_value=response) as post:
            self.assertEqual(ibvs.detect_nearest_hole(self.image_path),(8,8,.9))
            self.assertTrue(post.call_args.args[0].endswith("usb_hole11_nearest_hole"))
        response=self.response(payload={"code":200,"data":{"max_conf_hole":None}})
        with patch.object(ibvs.requests,"post",return_value=response):
            with self.assertRaises(ibvs.DetectionAPIError):
                ibvs.detect_nearest_hole(self.image_path)

    def test_tied_confidences_keep_first_hole_as_before(self):
        observed = ibvs.parse_detection_holes({"all_holes": [
            {"center_x": 1, "center_y": 2, "conf": .9},
            {"center_x": 3, "center_y": 4, "conf": .9}]})
        self.assertEqual(max(observed, key=lambda item: item[0][2])[0], (1, 2, .9))

    def test_dev_single_hole_selection_wins_over_optional_display_list(self):
        selected = {"center_x": 8, "center_y": 8, "conf": .7}
        display = {"center_x": 12, "center_y": 12, "conf": .99}
        for extra in ([display], []):
            response = self.response(payload={"code": 200, "data": {
                "max_conf_hole": selected, "all_holes": extra}})
            with patch.object(ibvs.requests, "post", return_value=response):
                self.assertEqual(ibvs.detect_hole(self.image_path), (8, 8, .7))
                self.assertIsNone(ibvs.detect_hole(self.image_path, target_hint=[100, 100]))
        response = self.response(payload={"code": 200, "data": {
            "max_conf_hole": None, "all_holes": [display]}})
        with patch.object(ibvs.requests, "post", return_value=response):
            self.assertIsNone(ibvs.detect_hole(self.image_path))

    def test_detection_failure_clears_previous_preview_result(self):
        for response in (self.response(503, text="unavailable"),
                         self.response(payload={"code": 200, "data": {"max_conf_hole": None}})):
            with self.subTest(response=response.status_code):
                preview = Mock()
                with patch.object(ibvs, "cap", preview), \
                        patch.object(ibvs.requests, "post", return_value=response):
                    self.assertIsNone(ibvs.detect_hole(self.image_path))
                self.assertTrue(all(call.args[0] is None
                                    for call in preview.update_detection.call_args_list))
                self.assertTrue(preview.update_detection.called)

    def test_bbox_clipping_and_offscreen_boxes(self):
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        with patch.object(ibvs.cv2, "rectangle", wraps=ibvs.cv2.rectangle) as rectangle:
            ibvs.draw_detection_box(frame, (-20, -30, 650, 450), (600, 400))
            self.assertEqual(rectangle.call_args.args[1:3], ((0, 0), (299, 199)))
            ibvs.draw_detection_box(frame, (700, 100, 800, 150), (600, 400))
            self.assertEqual(rectangle.call_count, 1)

    def test_annotation_read_error_preserves_detection_result(self):
        with patch.object(ibvs.requests, "post", return_value=self.success_response()), \
                patch.object(ibvs.cv2, "imread", side_effect=ibvs.cv2.error("read failed")):
            self.assertEqual(ibvs.detect_hole(self.image_path), (1200.5, 700.25, 0.9))

    def test_snapshots_use_their_own_detection_coordinates(self):
        paths = [self.directory / f"{prefix}_snapshot.jpg" for prefix in ("ALIGN", "OFFSET")]
        for path in paths:
            self.assertTrue(ibvs.cv2.imwrite(str(path), np.zeros((600, 1000, 3), dtype=np.uint8)))
        responses = [self.response(payload={"code": 200, "data": {"max_conf_hole": {
            "center_x": u, "center_y": v, "conf": 0.9,
        }}}) for u, v in ((600, 350), (800, 400))]
        with patch.object(ibvs, "capture_one_image", side_effect=paths) as capture, \
                patch.object(ibvs.requests, "post", side_effect=responses) as post:
            for prefix, path in zip(("ALIGN", "OFFSET"), paths):
                self.assertEqual(ibvs.capture_detection_image(prefix), path)
        self.assertEqual([call.kwargs["prefix"] for call in capture.call_args_list], ["ALIGN", "OFFSET"])
        self.assertEqual(post.call_count, 2)
        first = ibvs.cv2.imread(str(self.directory / "ALIGN_snapshot_detected.jpg"))
        second = ibvs.cv2.imread(str(self.directory / "OFFSET_snapshot_detected.jpg"))
        self.assertGreater(int(first[350, 600, 1]), 180)
        self.assertGreater(int(second[400, 800, 1]), 180)
        self.assertLess(int(second[350, 600, 1]), 30)

    def test_snapshot_protocol_error_keeps_original_without_raising(self):
        with patch.object(ibvs, "capture_one_image", return_value=self.image_path), \
                patch.object(ibvs, "detect_hole", side_effect=ibvs.DetectionAPIError("bad response")):
            self.assertEqual(ibvs.capture_detection_image("ALIGN"), self.image_path)
        self.assertTrue(self.image_path.is_file())

    def test_failed_snapshot_capture_does_not_request_detection(self):
        with patch.object(ibvs, "capture_one_image", return_value=None), \
                patch.object(ibvs, "detect_hole") as detect:
            self.assertIsNone(ibvs.capture_detection_image("OFFSET"))
        detect.assert_not_called()

    def test_temporary_http_failures_remain_retryable(self):
        for status in (408, 429, 500, 503):
            with self.subTest(status=status):
                with patch.object(ibvs.requests, "post", return_value=self.response(status, text="temporary")):
                    self.assertIsNone(ibvs.detect_hole(self.image_path))

    def test_connection_timeout_remains_retryable(self):
        with patch.object(ibvs.requests, "post", side_effect=requests.Timeout("timed out")):
            self.assertIsNone(ibvs.detect_hole(self.image_path))

    def test_missing_local_image_does_not_send_request(self):
        with patch.object(ibvs.requests, "post") as post:
            self.assertIsNone(ibvs.detect_hole(self.directory / "missing.jpg"))
        post.assert_not_called()

    def test_non_json_response_is_a_protocol_failure(self):
        with patch.object(ibvs.requests, "post", return_value=self.response(text="<html>error</html>")):
            with self.assertRaisesRegex(ibvs.DetectionAPIError, "JSON"):
                ibvs.detect_hole(self.image_path)

    def test_other_endpoint_schema_is_not_mistaken_for_no_detection(self):
        response = self.response(payload={"code": 200, "data": {
            "hole": {"center_x": 1.0, "center_y": 2.0, "conf": 0.9}
        }})
        with patch.object(ibvs.requests, "post", return_value=response):
            with self.assertRaisesRegex(ibvs.DetectionAPIError, "data.max_conf_hole"):
                ibvs.detect_hole(self.image_path)

    def test_invalid_hole_values_are_rejected(self):
        for hole in ({}, {"center_x": "bad", "center_y": 2, "conf": 0.9},
                     {"center_x": float("nan"), "center_y": 2, "conf": 0.9},
                     {"center_x": 1, "center_y": 2, "conf": 1.5}):
            with self.subTest(hole=hole):
                response = self.response(payload={"code": 200, "data": {"max_conf_hole": hole}})
                with patch.object(ibvs.requests, "post", return_value=response):
                    with self.assertRaises(ibvs.DetectionAPIError):
                        ibvs.detect_hole(self.image_path)

    def test_capture_names_differ_for_two_frames_in_the_same_second(self):
        camera = Mock()
        frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
        camera.read.return_value = (True, frame)
        with patch.object(ibvs, "cap", camera), \
                patch.object(ibvs, "PHOTO_DIR", str(self.directory)), \
                patch.object(ibvs, "datetime") as clock, \
                patch.object(ibvs, "last_saved_path", ""), \
                patch.object(ibvs, "_last_capture", None):
            clock.now.side_effect = [datetime(2026, 10, 19, 10, 54, 28, 100000),
                                     datetime(2026, 10, 19, 10, 54, 28, 200000)]
            first = ibvs.capture_one_image()
            second = ibvs.capture_one_image()
            self.assertNotEqual(first, second)
            self.assertTrue(Path(first).is_file())
            self.assertTrue(Path(second).is_file())
            with patch.object(ibvs.cv2, "imread", wraps=ibvs.cv2.imread) as read:
                self.assertIs(ibvs.read_captured_image(second), frame)
                read.assert_not_called()
                self.assertIsNotNone(ibvs.read_captured_image(first))
                read.assert_called_once_with(first)

    def test_failed_image_save_does_not_claim_success_or_upload_stale_file(self):
        camera = Mock()
        camera.read.return_value = (True, np.zeros((2160, 3840, 3), dtype=np.uint8))
        with patch.object(ibvs, "cap", camera), \
                patch.object(ibvs, "PHOTO_DIR", str(self.directory)), \
                patch.object(ibvs.cv2, "imwrite", return_value=False), \
                patch.object(ibvs, "last_saved_path", "previous.jpg"):
            self.assertIsNone(ibvs.capture_one_image())
            self.assertEqual(ibvs.last_saved_path, "")


def kwargs_without_timeout(kwargs):
    """Request.prepare 只处理请求体；连接超时由 Session.send 处理。"""
    return {key: value for key, value in kwargs.items() if key != "timeout"}


if __name__ == "__main__":
    unittest.main()
