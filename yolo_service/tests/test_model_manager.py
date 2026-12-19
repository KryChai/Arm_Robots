"""统一权重的启动校验、路径配置及并发复用。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
import time
from types import SimpleNamespace

import numpy as np
import pytest

from app.core import config
from app.core.exceptions import ServiceError


@pytest.fixture
def models(monkeypatch, tmp_path):
    from app.services import model_manager

    monkeypatch.setattr(config, "settings", replace(config.settings, models_dir=tmp_path))
    monkeypatch.setitem(config.MODEL_REGISTRY, "unified", replace(config.UNIFIED_MODEL, filename="detectAll.pt"))
    state = {"loads": [], "calls": [], "active": 0, "max_active": 0}
    counter_lock = Lock()

    class Detector:
        names = dict(enumerate(reversed(config.UNIFIED_CLASS_NAMES)))
        task = "detect"

        def __init__(self, path):
            state["loads"].append(path)

        def predict(self, **kwargs):
            with counter_lock:
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            time.sleep(.01)
            state["calls"].append(kwargs)
            with counter_lock:
                state["active"] -= 1
            return [SimpleNamespace(names=self.names, boxes=None)]

    monkeypatch.setattr(model_manager, "YOLO", Detector)
    return model_manager.ModelManager(), Detector, state, tmp_path / "detectAll.pt"


def test_startup_requires_only_unified_weights_and_can_retry_after_failure(models):
    manager, detector, state, weights = models
    with pytest.raises(FileNotFoundError, match="UNIFIED_MODEL_PATH"):
        manager.load_all()
    weights.touch()
    detector.names = {0: "hole7", 1: "bolt7", 2: "hole11", 3: "bolt11"}
    with pytest.raises(ValueError, match="basehole"):
        manager.load_all()
    assert manager._models == {}
    detector.names = dict(enumerate(reversed(config.UNIFIED_CLASS_NAMES)))
    manager.load_all()
    assert manager.class_id("basehole") == 0
    assert set(manager._models) == {"unified"}
    assert all(Path(path) == weights for path in state["loads"])


@pytest.mark.parametrize("bad_names", [
    [*config.UNIFIED_CLASS_NAMES[:-1], "hole7"],
    [*config.UNIFIED_CLASS_NAMES, "unexpected"],
])
def test_startup_rejects_duplicate_or_extra_classes(models, bad_names):
    manager, detector, _, weights = models
    weights.touch()
    detector.names = bad_names
    with pytest.raises(ValueError, match="八个不重复"):
        manager.load_all()


def test_startup_rejects_non_detection_model(models):
    manager, detector, _, weights = models
    weights.touch()
    detector.task = "segment"
    with pytest.raises(ValueError, match="task=detect"):
        manager.load_all()


def test_load_and_predictions_share_one_instance_and_lock(models):
    manager, _, state, weights = models
    weights.touch()
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda _: manager.load_all(), range(12)))
    image = np.zeros((20, 40, 3), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda conf: manager.predict_single("unified", image, conf), [.1, .5] * 6))
    assert all(result is not None for result in results)
    assert state["loads"] == [str(weights)]
    assert state["max_active"] == 1
    assert len(state["calls"]) == 12
    assert {call["conf"] for call in state["calls"]} == {.1, .5}
    assert all(call["imgsz"] == 1280 and call["verbose"] is False for call in state["calls"])
    assert all(set(call) == {"source", "conf", "imgsz", "verbose"} for call in state["calls"])


def test_predict_requires_startup_loading(models):
    with pytest.raises(ServiceError, match="尚未加载"):
        models[0].predict("unified", np.zeros((10, 10, 3)), .5)


@pytest.mark.parametrize("filename", ["custom.pt", "external/custom.pt"])
def test_model_path_environment_override(tmp_path, filename):
    model_path = tmp_path / filename
    env = {**os.environ, "UNIFIED_MODEL_PATH": str(model_path)}
    result = subprocess.run([
        sys.executable, "-c",
        "import json; from app.core.config import UNIFIED_MODEL, MODEL_REGISTRY; "
        "print(json.dumps([str(UNIFIED_MODEL.path), UNIFIED_MODEL.image_size, list(MODEL_REGISTRY)]))",
    ], cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == [str(model_path), 1280, ["unified"]]
