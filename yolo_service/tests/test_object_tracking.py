"""双类别孔位追踪：身份转换、辅助几何、漏检及原 HTTP 契约。无需模型权重。"""

import json
import logging
import math
import types

import cv2
import numpy as np
import pytest

from app.core import audit
from app.core.config import UNIFIED_CLASS_NAMES
from app.services.object_tracking import (
    BoltAssistedHoleTracker, parse_track_objects,
)
from app.services.ring_tracking import RingByteTracker, ring_tracker_registry
from app.services.tracking import HoleTracker, TrackerRegistry


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value

    def item(self):
        return self.value.item()


def ring(bolts=(), rotation=0.0, indices=range(8), center=(240, 200), scale=1.0, hole_size=11):
    objects = []
    for i in indices:
        angle = math.radians(10 + i * 45 + rotation)
        x = center[0] + 120 * scale * math.cos(angle)
        y = center[1] + 120 * scale * math.sin(angle)
        objects.append({
            "kind": f"bolt{hole_size}" if i in bolts else f"hole{hole_size}", "conf": .9,
            "center_x": x, "center_y": y,
            "x1": x - 8 * scale, "y1": y - 8 * scale,
            "x2": x + 8 * scale, "y2": y + 8 * scale,
        })
    return objects


def result_for(objects, names=None):
    names = names if names is not None else {0: "bolt11", 1: "hole11"}
    ids = {name: idx for idx, name in names.items()}
    return types.SimpleNamespace(names=names, boxes=[types.SimpleNamespace(
        cls=Tensor(ids[obj["kind"]]), conf=Tensor(obj["conf"]),
        xyxy=Tensor([[obj[k] for k in ("x1", "y1", "x2", "y2")]]),
    ) for obj in objects])


def ids_by_position(tracked, objects):
    return {i: min(tracked, key=lambda h: (
        (h["center_x"] - obj["center_x"]) ** 2
        + (h["center_y"] - obj["center_y"]) ** 2
    ))["hole_id"] for i, obj in enumerate(objects) if obj["kind"] == "hole11"}


@pytest.mark.parametrize("names", [{0: "hole11", 1: "bolt11"}, {0: "bolt11", 1: "hole11"}])
def test_parse_uses_names_and_filters_confidence(names):
    objects = ring(bolts={0})
    objects[2]["conf"] = .3
    parsed = parse_track_objects(result_for(objects, names), .5)
    assert len(parsed) == 7
    assert sum(o["kind"] == "bolt11" for o in parsed) == 1


def test_overlapping_cross_class_boxes_are_one_observation():
    hole = ring(indices=[0])[0]
    bolt = {**hole, "kind": "bolt11", "conf": .95}
    parsed = parse_track_objects(result_for([hole, bolt]), .5)
    assert len(parsed) == 1 and parsed[0]["kind"] == "bolt11"


def test_overlapping_same_class_boxes_are_deduplicated_by_confidence():
    original = ring(indices=[0])[0]
    duplicate = {**original, "conf": .6, "x1": original["x1"] + 2, "x2": original["x2"] + 2}
    original["conf"] = .95
    parsed = parse_track_objects(result_for([original, duplicate]), .5)
    assert len(parsed) == 1 and parsed[0]["conf"] == .95


def test_unknown_classes_fail_explicitly():
    with pytest.raises(ValueError, match="hole11.*bolt11"):
        parse_track_objects(types.SimpleNamespace(names={0: "hole", 1: "bolt"}, boxes=[]), .5)


def test_hole_becomes_bolt_without_renumbering_other_holes():
    tracker = BoltAssistedHoleTracker()
    first = ring(bolts={0, 4})
    tracked, circle = tracker.update_frame(first, 480, 400)
    before = ids_by_position(tracked, first)
    second = ring(bolts={0, 2, 4}, rotation=3)
    tracked, circle = tracker.update_frame(second, 480, 400)
    assert ids_by_position(tracked, second) == {i: tid for i, tid in before.items() if i != 2}
    assert len(tracked) == 5
    assert all(not h["missing"] for h in tracked)
    assert circle == pytest.approx({"circle_center_x": 240, "circle_center_y": 200, "radius": 120})
    # 单帧误分类后恢复为 hole，也应回到同一身份。
    recovered, _ = tracker.update_frame(ring(bolts={0, 4}, rotation=6), 480, 400)
    assert ids_by_position(recovered, ring(bolts={0, 4}, rotation=6)) == before


def test_last_hole_uses_bolts_to_fit_circle_and_all_bolts_return_no_holes():
    tracker = BoltAssistedHoleTracker()
    tracked, circle = tracker.update_frame(ring(bolts=set(range(7))), 480, 400)
    assert len(tracked) == 1 and tracked[0]["hole_id"] == 8
    assert circle is not None
    tracked, circle = tracker.update_frame(ring(bolts=set(range(8)), rotation=2), 480, 400)
    assert tracked == [] and circle is not None
    # 全部 bolt 的帧也会更新身份；恢复为 hole 时不新建编号。
    tracked, _ = tracker.update_frame(ring(bolts=set(range(7)), rotation=4), 480, 400)
    assert tracked[0]["hole_id"] == 8


def test_bolt_only_initialization_does_not_create_visible_holes():
    tracker = BoltAssistedHoleTracker()
    tracked, _ = tracker.update_frame(ring(bolts=set(range(8))), 480, 400)
    assert tracked == []
    tracked, _ = tracker.update_frame(ring(bolts={0, 1, 2, 3, 4, 6, 7}), 480, 400)
    assert [h["hole_id"] for h in tracked] == [6]


def test_missing_holes_age_even_when_the_entire_frame_is_empty():
    tracker = BoltAssistedHoleTracker()
    first, _ = tracker.update_frame(ring(bolts={0}), 480, 400)
    for _ in range(3):
        missing, circle = tracker.update_frame([], 480, 400)
        assert [h["hole_id"] for h in missing] == [h["hole_id"] for h in first]
        assert all(h["missing"] for h in missing)
        assert circle is None
    assert tracker.update_frame([], 480, 400)[0] == []
    later, _ = tracker.update_frame(ring(), 480, 400)
    assert min(h["hole_id"] for h in later) > 8


def test_sparse_frames_update_states_and_only_return_nearest_visible_hole():
    tracker = BoltAssistedHoleTracker()
    initial, _ = tracker.update_frame(ring(), 480, 400)
    sparse = ring(bolts={0}, indices=[0, 2])
    for _ in range(4):
        tracked, circle = tracker.update_frame(sparse, 480, 400)
        assert circle is None
        assert [h["hole_id"] for h in tracked] == [initial[2]["hole_id"]]
    recovered, _ = tracker.update_frame(ring(), 480, 400)
    assert 1 in [h["hole_id"] for h in recovered]  # bolt 辅助身份仍被保留
    assert 2 not in [h["hole_id"] for h in recovered]  # 未观测身份已超期


def test_sparse_initialization_rebases_when_real_circle_becomes_available():
    tracker = BoltAssistedHoleTracker()
    first, circle = tracker.update_frame(ring(indices=[2], center=(160, 140)), 800, 600)
    assert circle is None and first[0]["hole_id"] == 1
    all_objects = ring(center=(160, 140))
    tracked, circle = tracker.update_frame(all_objects, 800, 600)
    assert circle is not None
    assert ids_by_position(tracked, all_objects)[2] == 1


def test_gated_assignment_can_leave_tracks_unmatched_without_shifting_neighbors():
    tracker = BoltAssistedHoleTracker(max_angle_diff=15)
    # 第一个轨迹只能配第一观测，第二个轨迹没有合法观测；不能强迫全量匹配。
    row, col = tracker._assign(np.array([[2., 46.], [44., 90.]]))
    assert list(zip(row, col)) == [(0, 0)]


def test_registry_default_stays_legacy_and_sessions_are_isolated():
    registry = TrackerRegistry()
    assert type(registry.get("usb_hole7", "same")) is HoleTracker
    assisted = TrackerRegistry(BoltAssistedHoleTracker)
    a = assisted.get("usb_hole11", "a")
    b = assisted.get("usb_hole11", "b")
    a.update_frame(ring(), 480, 400)
    assert not b.is_initialized
    assisted.reset("usb_hole11", "a")
    assert not assisted.get("usb_hole11", "a").is_initialized
    assert assisted.get("usb_hole11", "b") is b


@pytest.fixture
def api(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.api.routers import tracking
    from app.core.exceptions import ServiceError, service_error_handler

    state = {"result": result_for(ring()), "calls": []}

    async def predict(key, image, conf):
        state["calls"].append((key, conf))
        return state["result"]

    app = FastAPI()

    @app.middleware("http")
    async def bind_request_id(request, call_next):
        audit.bind_request_id()
        from app.core.timing import timing_context
        with timing_context():
            return await call_next(request)

    app.include_router(tracking.router)
    app.add_exception_handler(ServiceError, service_error_handler)
    app.state.model_manager = types.SimpleNamespace(predict_single_async=predict)
    monkeypatch.setattr(ring_tracker_registry, "_trackers", {})
    _, encoded = cv2.imencode(".png", np.zeros((400, 480, 3), dtype=np.uint8))
    with TestClient(app) as client:
        yield client, encoded.tobytes(), state


def post_frame(api, session="default", *, hole_size=11, **params):
    client, image, _ = api
    return client.post(f"/api/usb_hole{hole_size}_track", params={"session_id": session, **params},
                       files={"file": ("frame.png", image, "image/png")})


def test_http_contract_model_selection_transitions_and_reset(api):
    client, _, state = api
    response = post_frame(api, conf=.6)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"code", "task", "data"}
    assert body["code"] == 200 and body["task"] == "usb_hole11_track"
    assert set(body["data"]) == {"msg", "holes", "bolts", "circle"}
    assert set(body["data"]["holes"][0]) == {
        "hole_id", "kind", "conf", "center_x", "center_y", "angle_deg", "missing",
    }
    assert body["data"]["holes"][0]["kind"] == "hole"
    assert body["data"]["bolts"] == []
    assert state["calls"] == [("unified", .1)]
    state["result"] = result_for(ring(bolts={2}))
    data = post_frame(api).json()["data"]
    assert [h["hole_id"] for h in data["holes"]] == [1, 2, 4, 5, 6, 7, 8]
    assert all(h["kind"] == "hole" for h in data["holes"])
    bolt, = data["bolts"]
    assert bolt["bolt_id"] == 3 and bolt["kind"] == "bolt" and not bolt["missing"]
    assert set(bolt) == {"bolt_id", "kind", "conf", "center_x", "center_y", "angle_deg", "missing"}
    assert client.post("/api/usb_hole11_track/reset").json() == {
        "code": 200, "task": "usb_hole11_track_reset", "data": {"msg": "追踪状态已重置"},
    }
    state["result"] = result_for(ring(indices=[5]))
    assert post_frame(api).json()["data"]["holes"][0]["hole_id"] == 1


@pytest.mark.parametrize("empty", [None, result_for([])])
def test_http_empty_frames_expire_tracks_and_sessions_do_not_mix(api, empty):
    post_frame(api, session="a")
    _, _, state = api
    state["result"] = empty
    assert post_frame(api, session="b").json()["data"]["holes"] == []
    for _ in range(3):
        data = post_frame(api, session="a").json()["data"]
        assert len(data["holes"]) == 8 and all(h["missing"] for h in data["holes"])
    assert post_frame(api, session="a").json()["data"]["holes"] == []


def test_hole7_uses_bolts_for_alignment_and_isolates_reset_from_hole11(api, caplog):
    client, _, state = api
    assert len(post_frame(api).json()["data"]["holes"]) == 8

    names = {0: "bolt7", 1: "hole7"}
    bolts = set(range(1, 8))
    state["result"] = result_for(ring(bolts=bolts, hole_size=7), names)
    with caplog.at_level(logging.INFO, logger="yolo_service"):
        response = post_frame(api, hole_size=7)
    assert response.status_code == 200
    assert response.json()["task"] == "usb_hole7_track"
    first = response.json()["data"]
    assert first["circle"] is not None and len(first["holes"]) == 1
    assert len(first["bolts"]) == 7 and all(b["kind"] == "bolt" for b in first["bolts"])
    fixed_id = first["holes"][0]["hole_id"]
    assert state["calls"] == [("unified", .1), ("unified", .1)]
    assert "usb_hole7_track timing" in caplog.text and "pose_circle_fit_ms=" in caplog.text
    assert "hole_candidates=1" in caplog.text and "bolt_candidates=7" in caplog.text

    moved = ring(bolts=bolts | {0}, rotation=4, center=(340, 240), hole_size=7)
    state["result"] = result_for(moved, names)
    tightened = post_frame(api, hole_size=7).json()["data"]
    assert tightened["holes"] == [] and tightened["circle"] is not None
    assert len(tightened["bolts"]) == 8 and all(b["kind"] == "bolt" for b in tightened["bolts"])

    moved[0].update(kind="hole7", conf=.3)
    state["result"] = result_for(moved, names)
    recovered = post_frame(api, hole_size=7).json()["data"]
    hole, = recovered["holes"]
    assert hole["hole_id"] == fixed_id and hole["conf"] == .3 and not hole["missing"]
    assert len(recovered["bolts"]) == 7
    assert fixed_id not in {b["bolt_id"] for b in recovered["bolts"]}

    assert client.post("/api/usb_hole7_track/reset").json()["task"] == "usb_hole7_track_reset"
    state["result"] = None
    assert post_frame(api, hole_size=7).json()["data"]["holes"] == []
    old_holes = post_frame(api).json()["data"]["holes"]
    assert len(old_holes) == 8 and all(hole["missing"] for hole in old_holes)


def test_shared_model_is_loaded_once_for_detection_and_both_tracking_sizes(api, tmp_path, monkeypatch):
    from dataclasses import replace

    from app.api.routers import holes
    from app.core import config
    from app.services import model_manager

    client, image, _ = api
    client.app.include_router(holes.router)
    monkeypatch.setattr(config, "settings", replace(config.settings, models_dir=tmp_path))
    monkeypatch.setitem(config.MODEL_REGISTRY, "unified", replace(config.UNIFIED_MODEL, filename="detectAll.pt"))
    loaded = []

    class Detector:
        names = dict(enumerate(config.UNIFIED_CLASS_NAMES))
        task = "detect"

        def __init__(self, path):
            loaded.append(path)

        def predict(self, source, conf, imgsz, verbose):
            assert conf in (.1, .5) and imgsz == 1280 and verbose is False
            return [result_for(ring(bolts={0}, hole_size=7) + ring(bolts={0}, hole_size=11), self.names)]

    monkeypatch.setattr(model_manager, "YOLO", Detector)
    weights = tmp_path / "detectAll.pt"
    weights.touch()
    manager = model_manager.ModelManager()
    client.app.state.model_manager = manager
    manager.load_all()
    manager.load_all()
    detected = client.post("/api/usb_hole7_detect", files={"file": ("frame.png", image, "image/png")})
    assert detected.status_code == 200
    assert detected.json()["data"]["max_conf_hole"] is not None
    for _ in range(2):
        assert len(post_frame(api, hole_size=7).json()["data"]["holes"]) == 7
        assert len(post_frame(api, hole_size=11).json()["data"]["holes"]) == 7
    assert loaded == [str(weights)]


@pytest.mark.parametrize("names", [
    {0: "hole7", 1: "bolt7", 2: "hole11", 3: "bolt11"},
    {0: "bolt11", 1: "hole7", 2: "bolt7", 3: "hole11"},
    dict(enumerate(UNIFIED_CLASS_NAMES)),
    dict(enumerate(reversed(UNIFIED_CLASS_NAMES))),
])
def test_model_filters_classes_before_tracking_and_keeps_sessions_separate(api, names):
    client, _, state = api
    seven = ring(bolts={0, 2}, center=(180, 180), hole_size=7)
    eleven = ring(bolts={1, 3, 5}, center=(300, 220), hole_size=11)
    noise = [{**seven[1], "kind": name} for name in names.values()
             if name in {"hole7_on_mid", "hole7_on_table", "hole11_on_table", "basehole"}]
    state["result"] = result_for(seven + eleven + noise, names)
    for size, expected, center in ((7, 6, (180, 180)), (11, 5, (300, 220))):
        parsed = parse_track_objects(state["result"], .5, hole_size=size)
        assert len(parsed) == 8
        assert {obj["kind"] for obj in parsed} == {f"hole{size}", f"bolt{size}"}
        response = post_frame(api, hole_size=size)
        assert response.status_code == 200
        data = response.json()["data"]
        assert len(data["holes"]) == expected
        assert len(data["bolts"]) == (2 if size == 7 else 3)
        assert "timings_ms" not in data
        assert data["circle"] == pytest.approx({
            "circle_center_x": center[0], "circle_center_y": center[1], "radius": 120})
    assert state["calls"] == [("unified", .1), ("unified", .1)]
    client.post("/api/usb_hole7_track/reset")
    state["result"] = None
    assert post_frame(api, hole_size=7).json()["data"]["holes"] == []
    assert len(post_frame(api, hole_size=11).json()["data"]["holes"]) == 5


def test_http_validation_and_wrong_model_classes(api):
    client, _, state = api
    assert post_frame(api, conf=1.1).status_code == 422
    assert client.post("/api/usb_hole11_track").status_code == 422
    assert client.post("/api/usb_hole11_track", files={"file": ("bad.png", b"bad")}).status_code == 400
    state["result"] = types.SimpleNamespace(names={0: "hole"}, boxes=[])
    response = post_frame(api)
    assert response.status_code == 500
    assert "hole11" in response.json()["error"]


@pytest.mark.parametrize("size", [7, 11])
def test_offline_replay_matches_current_http_tracking(api, tmp_path, size):
    from scripts.hole_track_dataset_test import run_group
    client, image, state = api
    names = {0: "hole7", 1: "bolt7", 2: "hole11", 3: "bolt11"}
    frames = []
    expected = []
    for index in range(5):
        objects = ring(bolts={0, 2} if index < 2 else {0, 2, 3}, rotation=index * 2,
                       hole_size=size)
        objects += ring(center=(350, 250), hole_size=11 if size == 7 else 7)
        if index == 1:
            objects[1]["conf"] = .3
        result = result_for(objects, names) if index != 3 else None
        frames.append(result)
        state["result"] = result
        expected.append(post_frame(api, hole_size=size).json()["data"])
        (tmp_path / f"{index:03d}.png").write_bytes(image)
    (tmp_path / "001_detected.jpg").write_bytes(b"skip overlay")
    (tmp_path / "notes.txt").write_text("ignore")

    class Detector:
        def __init__(self):
            self.iterator = iter(frames)
        def predict(self, source, conf, imgsz, verbose):
            assert source.shape == (400, 480, 3)
            assert conf == .1 and imgsz == 1280
            return [next(self.iterator)]

    rows, summary = run_group(Detector(), tmp_path, "sequence", None, .5, False, hole_size=size)
    assert len(rows) == summary["frames"] == 5
    assert summary["identity_metrics"] is None
    for row, online in zip(rows, expected):
        assert row["holes"] == online["holes"]
        assert row["bolts"] == online["bolts"]
        assert row["circle"] == online["circle"]
        assert row["image_size"] == {"width": 480, "height": 400}
        assert all(key.endswith("_ms") for key in row["timings_ms"])
        assert "frame_total_ms" in row["timings_ms"]


def test_annotated_identity_metrics_do_not_count_internal_ids_as_ground_truth():
    from scripts.hole_track_dataset_test import identity_metrics
    labels = [{"object_id": "physical_A", "hole_size": 7, "kind": "hole7", "center_x": 10, "center_y": 20}]
    history = {}
    holes = [{"hole_id": 1, "center_x": 10, "center_y": 20, "missing": False}]
    assert identity_metrics(holes, labels, 7, history, 5)["id_switches"] == 0
    holes[0]["hole_id"] = 4
    assert identity_metrics(holes, labels, 7, history, 5)["id_switches"] == 1
    holes[0]["missing"] = True
    assert identity_metrics(holes, labels, 7, history, 5)["matched_gt_holes"] == 0
    assert identity_metrics(holes, labels, 11, history, 5)["visible_gt_holes"] == 0


def test_http_logs_tracking_stages_and_keeps_timing_in_jsonl_summary(api, caplog, tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "settings", types.SimpleNamespace(
        log_dir=tmp_path, business_log_enabled=True, business_log_retention_days=30,
    ))
    _, _, state = api
    with caplog.at_level(logging.INFO, logger="yolo_service"):
        for rotation in (0, 2, 4):
            detections = ring(indices=[2, 3, 4], bolts={4}, rotation=rotation)
            if rotation == 2:
                detections[1]["conf"] = .3
            state["result"] = result_for(detections)
            state["result"].speed = {"preprocess": .12, "inference": 1.25, "postprocess": .28}
            assert post_frame(api, session="timed").status_code == 200

    messages = [record.getMessage() for record in caplog.records
                if "usb_hole11_track timing" in record.getMessage()]
    path, = (tmp_path / "business").glob("tracking_*.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    summaries = [row for row in rows if row["kind"] == "summary"]
    assert len(messages) == len(summaries) == 3
    assert all("timings_ms" not in row for row in rows if row["kind"] in ("hole", "bolt"))
    assert sum(row["kind"] == "bolt" for row in rows) == 3
    assert all(row["tracked_holes"] == 2 and row["tracked_bolts"] == 1
               for row in rows if row["kind"] == "summary")
    common = {
        "upload_read_ms", "image_decode_ms", "image_read_decode_ms", "session_lookup_ms", "session_wait_ms", "yolo_predict_ms",
        "yolo_preprocess_ms", "yolo_inference_ms", "yolo_postprocess_ms",
        "detection_parse_ms", "detection_dedup_ms", "track_ms", "track_prepare_ms", "pose_circle_fit_ms",
        "box_alignment_ms", "template_gate_ms", "bytetrack_ms", "bytetrack_kalman_ms",
        "bytetrack_high_match_ms", "bytetrack_low_match_ms", "bytetrack_confirm_ms", "bytetrack_init_ms",
        "template_match_ms", "response_circle_fit_ms", "track_output_ms", "handler_ms",
        "appearance_ms", "motion_estimate_ms",
    }
    pose_stages = (set(), {"rotation_gate_ms", "two_point_pose_ms"}, {"rotation_gate_ms", "polar_match_ms"})
    for message, summary, extra in zip(messages, summaries, pose_stages):
        assert f"rid={summary['request_id']} | usb_hole11_track timing session_id='timed' status=ok" in message
        assert summary["request_id"] and summary["session_id"] == "timed"
        elapsed = summary["timings_ms"]
        assert elapsed.keys() == common.union(extra)
        assert all(value >= 0 for value in elapsed.values())
        assert elapsed["yolo_inference_ms"] == 1.25
        fields = dict(field.split("=") for field in message.split(" | ")[-1].split())
        assert float(fields["audit_write_ms"]) >= 0
        assert all(float(fields[key]) == value for key, value in elapsed.items())
        assert fields["hole_candidates"] == "2" and fields["bolt_candidates"] == "1"
    assert "low_candidates=1" in messages[1]


def test_http_timing_log_identifies_frame_failure_and_skipped_stages(api, caplog):
    _, _, state = api
    state["result"] = types.SimpleNamespace(names={0: "hole"}, boxes=[])
    assert post_frame(api, session="invalid").status_code == 500
    message, = [record.getMessage() for record in caplog.records if "usb_hole11_track timing" in record.getMessage()]
    assert "session_id='invalid' status=error" in message
    assert "yolo_predict_ms=" in message and "detection_parse_ms=" in message
    assert "detection_dedup_ms=" not in message and "bytetrack_ms=" not in message


def test_ring_alignment_preserves_ids_and_returns_original_image_coordinates():
    tracker = RingByteTracker()
    first, _, _ = tracker.update_frame(ring(), 900, 700)
    for frame in range(1, 7):
        detections = ring(center=(650, 430), rotation=frame * 7, scale=1.2)
        detections[2]["conf"] = .30
        holes, bolts, circle = tracker.update_frame(list(reversed(detections)), 900, 700)
        assert bolts == []
        assert len(holes) == 8 and all(not h["missing"] for h in holes)
        assert ids_by_position(holes, detections) == ids_by_position(first, ring())
        assert holes[2]["conf"] == .30
        assert holes[2]["center_x"] == pytest.approx(detections[2]["center_x"])
        assert circle == pytest.approx({"circle_center_x": 650, "circle_center_y": 430, "radius": 144})


def test_two_strong_points_enable_low_score_rescue_after_large_translation():
    tracker = RingByteTracker()
    tracker.update_frame(ring(indices=[2, 3, 4]), 900, 700)
    detections = ring(indices=[2, 3, 4], center=(650, 430), rotation=3)
    detections[1]["conf"] = .30
    # A weak observation at a fourth site cannot create a new template slot.
    weak_new = {**ring(indices=[6], center=(650, 430), rotation=3)[0], "conf": .30}
    holes, bolts, circle = tracker.update_frame(detections + [weak_new], 900, 700)
    assert circle is not None and bolts == []
    assert [h["hole_id"] for h in holes] == [1, 2, 3]
    assert all(not h["missing"] for h in holes)
    assert holes[1]["conf"] == .30


def test_template_can_grow_after_a_sparse_first_frame():
    tracker = RingByteTracker()
    first, bolts, circle = tracker.update_frame(ring(indices=[2]), 600, 400)
    assert circle is None and bolts == [] and first[0]["hole_id"] == 1
    for _ in range(2):
        holes, bolts, circle = tracker.update_frame(ring(), 600, 400)
    assert circle is not None and len(holes) == 8 and bolts == []
    assert ids_by_position(holes, ring())[2] == 1


def test_template_restores_ids_after_slots_leave_the_image_past_track_buffer():
    tracker = RingByteTracker()
    first, _, _ = tracker.update_frame(ring(center=(300, 200)), 600, 400)
    for frame in range(1, 5):
        moved = ring(center=(555, 200), rotation=2 * frame)
        visible = [d for d in moved if d["center_x"] < 600]
        holes, _, _ = tracker.update_frame(visible, 600, 400)
        assert [h["hole_id"] for h in holes if not h["missing"]] == [3, 4, 5, 6, 7]
    assert len(holes) == 5

    returning = ring(center=(300, 200), rotation=10)
    holes, _, _ = tracker.update_frame(returning, 600, 400)
    assert [h["hole_id"] for h in holes] == [3, 4, 5, 6, 7]

    returned = ring(center=(300, 200), rotation=12)
    holes, _, _ = tracker.update_frame(returned, 600, 400)
    assert len(holes) == 8 and all(not h["missing"] for h in holes)
    assert ids_by_position(holes, returned) == ids_by_position(first, ring(center=(300, 200)))


def test_ring_tracker_returns_holes_and_bolts_with_shared_slot_ids():
    tracker = RingByteTracker()
    holes, bolts, circle = tracker.update_frame(ring(bolts={2}), 480, 400)
    assert circle is not None
    assert [h["hole_id"] for h in holes] == [1, 2, 4, 5, 6, 7, 8]
    assert all(h["kind"] == "hole" for h in holes)
    bolt, = bolts
    assert bolt["bolt_id"] == 3 and bolt["kind"] == "bolt" and not bolt["missing"]
    assert {h["hole_id"] for h in holes}.isdisjoint({b["bolt_id"] for b in bolts})

    # 孔转为螺栓：同一槽位编号不变，从 holes 移到 bolts。
    holes, bolts, _ = tracker.update_frame(ring(bolts={2, 4}, rotation=2), 480, 400)
    assert [h["hole_id"] for h in holes] == [1, 2, 4, 6, 7, 8]
    assert [b["bolt_id"] for b in bolts] == [3, 5]

    # 螺栓恢复为孔：编号不变，从 bolts 移回 holes。
    holes, bolts, _ = tracker.update_frame(ring(bolts={2}, rotation=3), 480, 400)
    assert [h["hole_id"] for h in holes] == [1, 2, 4, 5, 6, 7, 8]
    assert [b["bolt_id"] for b in bolts] == [3]


def test_bolt_missing_retention_and_expiry_matches_hole_retention():
    tracker = RingByteTracker()
    tracker.update_frame(ring(bolts={2}), 480, 400)
    for _ in range(3):
        holes, bolts, circle = tracker.update_frame([], 480, 400)
        assert circle is None
        assert len(holes) == 7 and all(h["missing"] for h in holes)
        assert len(bolts) == 1 and bolts[0]["bolt_id"] == 3 and bolts[0]["missing"]
    holes, bolts, _ = tracker.update_frame([], 480, 400)
    assert holes == [] and bolts == []


def test_no_circle_fallback_keeps_nearest_visible_per_kind():
    tracker = RingByteTracker()
    tracker.update_frame(ring(bolts={0}), 480, 400)
    holes, bolts, circle = tracker.update_frame(ring(indices=[1, 2]), 480, 400)
    assert circle is None
    assert len(holes) == 1 and holes[0]["kind"] == "hole"
    assert len(bolts) == 1 and bolts[0]["missing"] and bolts[0]["bolt_id"] == 1


@pytest.mark.parametrize("size, alias", [(7, "hole7_on_table"), (11, "hole11_on_table")])
def test_on_table_only_frames_are_not_tracked(size, alias):
    """detect 接口兼容 *_on_table，但追踪链路必须忽略这些类别。"""
    names = {0: f"hole{size}", 1: f"bolt{size}", 2: alias}
    table_hole = {"kind": alias, "conf": .95, "center_x": 100, "center_y": 100,
                  "x1": 90, "y1": 90, "x2": 110, "y2": 110}
    parsed = parse_track_objects(result_for([table_hole], names), .5, hole_size=size)
    assert parsed == []
    tracker = RingByteTracker()
    holes, bolts, circle = tracker.update_frame(parsed, 480, 400)
    assert holes == [] and bolts == [] and circle is None
