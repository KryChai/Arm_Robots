from unittest.mock import Mock

import numpy as np
import pytest

from loader_app.config.settings import ServiceSettings
from loader_app.core.exceptions import ServiceError
from loader_app.services.detection_client import DetectionClient
from parameters import phase1, rotary_pick


@pytest.mark.parametrize(("key", "route"), [
    (phase1.PICK_MODEL, "usb_hole7_on_table_circle_fit"),
    (rotary_pick.PICK_MODEL, "usb_hole11_on_table_circle_fit"),
    ("hat_on_table_hole7_circle_fit", "usb_hole7_on_table_circle_fit"),
    ("mid_on_table_hole11_circle_fit", "usb_hole11_on_table_circle_fit"),
    ("mid_on_table_hole7_circle_fit", "hole7_mid_on_base_circle_fit"),
    ("hole7_on_mid_circle_fit", "hole7_mid_on_base_circle_fit"),
    ("hole7_mid_on_base_circle_fit", "hole7_mid_on_base_circle_fit"),
    ("base_hole_circle_fit", "usb_base_hole_circle_fit"),
])
def test_circle_fit_upload_uses_current_routes(key, route, monkeypatch):
    body = {
        "code": 200,
        "task": route,
        "data": {
            "coordinate_frame": "original_image_pixels",
            "all_holes": [{"center_x": 12, "center_y": 8, "conf": 0.91,
                           "x1": 10, "y1": 6, "x2": 14, "y2": 10}],
            "fit_circle": {"circle_center_x": 16, "circle_center_y": 8, "radius": 4},
            "fit_quality": {"valid": True, "point_count": 4},
        },
    }
    client = DetectionClient(ServiceSettings())
    post = Mock(return_value=Mock(status_code=200, json=Mock(return_value=body)))
    monkeypatch.setattr(client._session, "post", post)
    try:
        result = client.detect_image(key, np.zeros((32, 32, 3), np.uint8), conf=0.65)
    finally:
        client.close()

    assert post.call_args.args == (f"{client.base_url}/api/{route}",)
    assert post.call_args.kwargs["params"] == {"conf": 0.65}
    assert post.call_args.kwargs["files"]["file"][2] == "image/jpeg"
    assert result.best.center == (12, 8)
    assert result.best.bbox_xyxy == (10, 6, 14, 10)
    assert (result.circle.center, result.circle.radius) == ((16, 8), 4)
    assert result.fit_quality == body["data"]["fit_quality"]


def test_rejected_backend_circle_keeps_detections_for_local_fit(monkeypatch):
    data = {
        "coordinate_frame": "original_image_pixels",
        "all_holes": [{"center_x": 12, "center_y": 8, "conf": 0.91}],
        "fit_circle": None,
        "fit_quality": {"valid": False, "reason": "fewer_than_three_points"},
    }
    client = DetectionClient(ServiceSettings())
    response = Mock(status_code=200, json=Mock(return_value={"code": 200, "data": data}))
    monkeypatch.setattr(client._session, "post", Mock(return_value=response))
    image = np.zeros((32, 32, 3), np.uint8)
    try:
        result = client.detect_image(phase1.PICK_MODEL, image)
        assert result.circle is None
        assert result.detections[0].center == (12, 8)
        assert result.fit_quality["reason"] == "fewer_than_three_points"

        data["coordinate_frame"] = "normalized"
        with pytest.raises(ServiceError, match="原图像素"):
            client.detect_image(phase1.PICK_MODEL, image)
    finally:
        client.close()
