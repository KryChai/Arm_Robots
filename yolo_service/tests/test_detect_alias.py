"""单孔检测接口的类别兼容：主类别优先，缺失时回退到 *_on_table。"""

import types

import numpy as np
import pytest

from app.services.detection import build_best_hole_data

NAMES = {
    0: "hole7", 1: "bolt7", 2: "hole11", 3: "bolt11",
    4: "hole7_on_mid", 5: "hole7_on_table", 6: "hole11_on_table", 7: "basehole",
}


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value

    def item(self):
        return self.value.item()


def make_result(detections, names=NAMES):
    """detections: [(class_name, conf, (x1, y1, x2, y2)), ...]"""
    ids = {name: idx for idx, name in names.items()}
    boxes = [
        types.SimpleNamespace(
            cls=Tensor(ids[name]), conf=Tensor(conf),
            xyxy=Tensor([[x1, y1, x2, y2]]),
        )
        for name, conf, (x1, y1, x2, y2) in detections
    ]
    return types.SimpleNamespace(names=names, boxes=boxes)


@pytest.mark.parametrize(
    "primary, alias",
    [("hole7", "hole7_on_table"), ("hole11", "hole11_on_table")],
)
def test_falls_back_to_on_table_class(primary, alias):
    result = make_result([(alias, .91, (100, 100, 140, 140))])
    data = build_best_hole_data(
        result, .5, class_name=primary, fallback_names=(alias,),
    )
    hole = data["max_conf_hole"]
    assert hole is not None
    assert hole["class_name"] == alias
    assert hole["center_x"] == 120.0 and hole["center_y"] == 120.0


@pytest.mark.parametrize(
    "primary, alias",
    [("hole7", "hole7_on_table"), ("hole11", "hole11_on_table")],
)
def test_primary_class_wins_even_with_lower_confidence(primary, alias):
    result = make_result([
        (primary, .60, (0, 0, 20, 20)),
        (alias, .99, (100, 100, 160, 160)),
    ])
    data = build_best_hole_data(
        result, .5, class_name=primary, fallback_names=(alias,),
    )
    hole = data["max_conf_hole"]
    assert hole["class_name"] == primary
    assert hole["center_x"] == 10.0


def test_no_detection_returns_null():
    result = make_result([("bolt7", .99, (0, 0, 20, 20))])
    data = build_best_hole_data(
        result, .5, class_name="hole7", fallback_names=("hole7_on_table",),
    )
    assert data["max_conf_hole"] is None


def test_missing_alias_class_is_skipped():
    """旧权重没有 on_table 类别时不应抛 KeyError，仍按主类别返回。"""
    names = {0: "hole7", 1: "bolt7"}
    result = make_result([("hole7", .88, (10, 10, 30, 30))], names=names)
    data = build_best_hole_data(
        result, .5, class_name="hole7", fallback_names=("hole7_on_table",),
    )
    assert data["max_conf_hole"]["class_name"] == "hole7"
    assert data["max_conf_hole"]["center_x"] == 20.0
