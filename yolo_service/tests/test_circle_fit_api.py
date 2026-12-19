"""上料臂整圈拟合：模型选择、真实 multipart、几何参数与日志契约。"""

import json
import logging
import sys
import types
from datetime import datetime

import cv2
import numpy as np
import pytest

from app.core import audit
from app.core.config import UNIFIED_CLASS_NAMES, UNIFIED_MODEL


ROUTES = (
    ("usb_hole11_on_table_circle_fit", "hole11_on_table", 6),
    ("usb_hole7_on_table_circle_fit", "hole7_on_table", 5),
    ("hole7_mid_on_base_circle_fit", "hole7_on_mid", 4),
    ("usb_base_hole_circle_fit", "basehole", 7),
)


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value

    def item(self):
        return self.value.item()


def result_for(points, conf=.9, class_id=4):
    return types.SimpleNamespace(names=dict(enumerate(UNIFIED_CLASS_NAMES)), boxes=[types.SimpleNamespace(
        cls=Tensor(class_id), conf=Tensor(conf),
        xyxy=Tensor([[x-2, y-2, x+2, y+2]]),
    ) for x, y in points])


@pytest.fixture
def api(monkeypatch, tmp_path):
    stub = types.ModuleType("ultralytics")
    stub.YOLO = object
    monkeypatch.setitem(sys.modules, "ultralytics", stub)
    from fastapi.testclient import TestClient
    from app.main import create_app
    from app.services.model_manager import ModelManager

    monkeypatch.setattr(audit, "settings", types.SimpleNamespace(
        log_dir=tmp_path, business_log_enabled=True, business_log_retention_days=30))
    # Four actual box centers lie on a known circle; only the inference is mocked.
    points = [(80, 60), (50, 90), (20, 60), (50, 30)]
    mixed = result_for([])
    for class_id in range(8):
        mixed.boxes += result_for(points, class_id=class_id).boxes
    state = {"result": mixed,
             "calls": [], "error": None}

    async def predict(self, key, image, conf):
        state["calls"].append((key, conf))
        if state["error"]:
            raise state["error"]
        return state["result"]

    monkeypatch.setattr(ModelManager, "load_all", lambda self: None)
    monkeypatch.setattr(ModelManager, "class_id", lambda self, name: UNIFIED_CLASS_NAMES.index(name))
    monkeypatch.setattr(ModelManager, "predict_single_async", predict)
    _, encoded = cv2.imencode(".png", np.zeros((120, 160, 3), np.uint8))
    with TestClient(create_app(), raise_server_exceptions=False) as client:
        yield client, encoded.tobytes(), state, tmp_path


def post(api, endpoint, **kwargs):
    client, image, _, _ = api
    return client.post("/api/" + endpoint, files={"file": ("frame.png", image, "image/png")}, **kwargs)


@pytest.mark.parametrize("endpoint,class_name,class_id", ROUTES)
def test_models_circle_parameters_and_timing_logs(api, caplog, endpoint, class_name, class_id):
    key, filename = UNIFIED_MODEL.key, UNIFIED_MODEL.path.name
    caplog.set_level(logging.INFO, logger="yolo_service")
    response = post(api, endpoint, params={"conf": .6})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["task"] == endpoint
    data = body["data"]
    assert api[2]["calls"] == [(key, .6)]
    assert UNIFIED_MODEL.path.name == data["model_file"] == filename
    assert data["model_key"] == key
    assert data["request_id"]
    assert "timings_ms" not in data
    assert data["fit_quality"]["valid"]
    assert data["fit_quality"]["point_count"] == 4
    assert data["fit_parameters"] == {
        "class_id": class_id, "min_points": 3, "residual_max_radius_ratio": .1}
    circle = data["fit_circle"]
    assert [circle["circle_center_x"], circle["circle_center_y"], circle["radius"],
            circle["diameter"]] == pytest.approx([50, 60, 30, 60])
    assert circle["equation"] == pytest.approx({
        "h": 50, "k": 60, "r_squared": 900, "D": -100, "E": -120, "F": 5200})
    for hole in data["all_holes"]:
        x, y = hole["center_x"], hole["center_y"]
        assert x*x + y*y - 100*x - 120*y + 5200 == pytest.approx(0)

    log_path = api[3] / "business" / f"detect_{datetime.now():%Y-%m-%d}.jsonl"
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 5
    summary = rows[-1]
    assert summary["request_id"] == data["request_id"]
    assert summary["endpoint"] == endpoint
    assert summary["model_file"] == filename
    assert summary["fit_circle"] == circle
    assert summary["fit_parameters"] == data["fit_parameters"]
    assert summary["fit_quality"]["valid"]
    assert {"upload_read_ms", "image_decode_ms", "yolo_predict_ms", "detection_parse_ms", "circle_fit_ms",
            "processing_total_ms"} <= summary["timings_ms"].keys()
    assert all(value >= 0 for value in summary["timings_ms"].values())
    line = next(r.getMessage() for r in caplog.records if "整圈圆拟合" in r.getMessage())
    for value in (endpoint, filename, "status=ok", "yolo_predict_ms=", "circle_fit_ms=", "audit_write_ms="):
        assert value in line


def test_openapi_replaces_old_paths_and_documents_parameters(api):
    spec = api[0].get("/openapi.json").json()
    for endpoint, _, _ in ROUTES:
        operation = spec["paths"]["/api/" + endpoint]["post"]
        assert operation["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith(
            "/CircleFitResponse")
    for endpoint in (
        "usb_hole7_circle_fit",
        "usb_hole11_circle_fit",
        "hole7_on_mid",
        "hole7_on_mid_circle_fit",
        "hat_on_table_hole7_circle_fit",
        "mid_on_table_hole7_circle_fit",
        "mid_on_table_hole11_circle_fit",
        "base_hole_circle_fit",
    ):
        assert "/api/" + endpoint not in spec["paths"]
        assert post(api, endpoint).status_code == 404
    properties = spec["components"]["schemas"]["CircleFitData"]["properties"]
    assert {"fit_circle", "fit_parameters", "fit_quality"} <= properties.keys()
    assert "timings_ms" not in properties


@pytest.mark.parametrize("result,reason", [
    (None, "no_result"),
    (result_for([]), "fewer_than_three_points"),
    (result_for([(50, 60), (80, 60)]), "fewer_than_three_points"),
    (result_for([(20, 30), (30, 40), (40, 50)]), "collinear_or_ill_conditioned"),
])
def test_unfittable_results_keep_holes_and_explicit_quality(api, caplog, result, reason):
    caplog.set_level(logging.INFO, logger="yolo_service")
    api[2]["result"] = result
    response = post(api, "hole7_mid_on_base_circle_fit")
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert data["fit_circle"] is None
    assert data["fit_quality"]["valid"] is False
    assert data["fit_quality"]["reason"] == reason
    assert data["fit_quality"]["point_count"] == len(data["all_holes"])
    assert "timings_ms" not in data
    assert any("status=rejected" in r.getMessage() for r in caplog.records)


def test_class_and_confidence_filtering(api):
    strong = api[2]["result"]
    strong.boxes += result_for([(40, 40)], conf=.4).boxes
    strong.boxes += result_for([(45, 45)], class_id=1).boxes
    data = post(api, "hole7_mid_on_base_circle_fit").json()["data"]
    assert len(data["all_holes"]) == 4
    assert data["fit_quality"]["valid"]


def test_invalid_upload_and_confidence(api):
    endpoint = "hole7_mid_on_base_circle_fit"
    assert post(api, endpoint, params={"conf": 1.1}).status_code == 422
    assert api[0].post(f"/api/{endpoint}", files={"file": ("bad.png", b"invalid")}).status_code == 400
    assert not api[2]["calls"]


def test_prediction_failure_is_timed_in_error_log(api, caplog):
    api[2]["error"] = RuntimeError("test inference failure")
    response = post(api, "hole7_mid_on_base_circle_fit")
    assert response.status_code == 500
    line = next(r.getMessage() for r in caplog.records if "整圈圆拟合" in r.getMessage())
    assert "status=error" in line
    assert "yolo_predict_ms=" in line and "processing_total_ms=" in line


@pytest.mark.parametrize("size,best_x,nearest_x", [(7, 40, 70), (11, 120, 90)])
def test_usb_detection_and_nearest_hole_filter_shared_model_by_class(api, size, best_x, nearest_x):
    names = {0: "bolt7", 1: "hole11", 2: "bolt11", 3: "hole7"}
    boxes = (
        result_for([(80, 60)], .99, 0).boxes
        + result_for([(81, 60)], .98, 2).boxes
        + result_for([(40, 60)], .85, 3).boxes
        + result_for([(70, 60)], .7, 3).boxes
        + result_for([(120, 60)], .9, 1).boxes
        + result_for([(90, 60)], .75, 1).boxes
    )
    api[2]["result"] = types.SimpleNamespace(names=names, boxes=boxes)

    detected = post(api, f"usb_hole{size}_detect")
    nearest = post(api, f"usb_hole{size}_nearest_hole")
    assert detected.status_code == nearest.status_code == 200
    assert detected.json()["data"]["max_conf_hole"]["center_x"] == best_x
    assert nearest.json()["data"]["hole"]["center_x"] == nearest_x
    assert api[2]["calls"] == [("unified", .5), ("unified", .5)]


@pytest.mark.parametrize("class_name,class_id", [("bolt7", 1), ("bolt11", 3), ("hole7", 0), ("hole11", 2)])
def test_judge_filters_eight_classes_and_low_confidence(api, class_name, class_id):
    api[2]["result"].boxes += result_for([(100, 100)], conf=.3, class_id=class_id).boxes
    response = post(api, class_name + "_judge")
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert len(data["detections"]) == 4
    assert {d["class_id"] for d in data["detections"]} == {class_id}
    assert {d["class_name"] for d in data["detections"]} == {class_name}
    assert api[2]["calls"] == [("unified", .5)]


@pytest.mark.parametrize("endpoint,class_name,class_id", ROUTES)
def test_circle_fit_uses_names_when_model_ids_are_reordered(api, endpoint, class_name, class_id):
    names = dict(enumerate(reversed(UNIFIED_CLASS_NAMES)))
    actual_id = next(idx for idx, name in names.items() if name == class_name)
    result = result_for([(80, 60), (50, 90), (20, 60), (50, 30)], class_id=actual_id)
    result.names = names
    api[2]["result"] = result
    data = post(api, endpoint).json()["data"]
    assert data["fit_parameters"]["class_id"] == actual_id
    assert data["fit_quality"]["valid"]


def test_experiment_model_routes_are_removed(api):
    paths = api[0].get("/openapi.json").json()["paths"]
    assert not any("graduate_exp" in path for path in paths)
    assert post(api, "graduate_exp/yolo26n/detect").status_code == 404
