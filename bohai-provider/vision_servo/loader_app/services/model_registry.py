"""检测模型注册表。

服务端 /api/* 每个接口对应一个业务模型。这里把接口按用途归类并声明其
返回结构，保留取件及底座圆环接口，结果解析以此为来源。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple


class ResultShape(str, Enum):
    """返回体 data 的结构类型。

    BEST_POINT  data.max_conf_hole 单个最高置信度点
    CIRCLE_FIT  data.all_holes 列表 + data.fit_circle 拟合圆
    JUDGEMENT   data.detections 列表，含 class_name(yes/no) 是非判断
    """

    BEST_POINT = "best_point"
    CIRCLE_FIT = "circle_fit"
    JUDGEMENT = "judgement"


@dataclass(frozen=True)
class ModelSpec:
    """一个检测模型的元信息。"""

    key: str
    label: str
    endpoint: str
    shape: ResultShape
    category: str
    description: str = ""

    @property
    def display_name(self) -> str:
        return f"[{self.category}] {self.label}"


_MODELS: Tuple[ModelSpec, ...] = (
    ModelSpec(
        key="usb_hole7_on_table_circle_fit",
        label="台面盖板 7 mm 孔拟合圆",
        endpoint="/api/usb_hole7_on_table_circle_fit",
        shape=ResultShape.CIRCLE_FIT,
        category="拟合圆检测",
    ),
    ModelSpec(
        key="usb_hole11_on_table_circle_fit",
        label="台面回转工件 11 mm 孔拟合圆",
        endpoint="/api/usb_hole11_on_table_circle_fit",
        shape=ResultShape.CIRCLE_FIT,
        category="拟合圆检测",
    ),
    ModelSpec(
        key="hole7_on_mid_circle_fit",
        label="回转工件 7 mm 孔拟合圆",
        endpoint="/api/hole7_mid_on_base_circle_fit",
        shape=ResultShape.CIRCLE_FIT,
        category="拟合圆检测",
    ),
    ModelSpec(
        key="hole7_mid_on_base_circle_fit",
        label="盖板放置目标 7 mm 孔拟合圆",
        endpoint="/api/hole7_mid_on_base_circle_fit",
        shape=ResultShape.CIRCLE_FIT,
        category="拟合圆检测",
    ),
    ModelSpec(
        key="base_hole_circle_fit",
        label="基座螺孔拟合圆",
        endpoint="/api/usb_base_hole_circle_fit",
        shape=ResultShape.CIRCLE_FIT,
        category="拟合圆检测",
    ),
)

_BY_KEY: Dict[str, ModelSpec] = {m.key: m for m in _MODELS}
_LEGACY_KEYS = {
    "hat_on_table_hole7_circle_fit": "usb_hole7_on_table_circle_fit",
    "mid_on_table_hole11_circle_fit": "usb_hole11_on_table_circle_fit",
    "mid_on_table_hole7_circle_fit": "hole7_on_mid_circle_fit",
}


def all_models() -> List[ModelSpec]:
    """返回全部模型，按类别再按标签排序，供命令行参数检查使用。"""
    return sorted(_MODELS, key=lambda m: (m.category, m.label))


def model_keys() -> List[str]:
    return [m.key for m in all_models()]


def get_model(key: str) -> ModelSpec:
    """按 key 取模型，不存在时抛 KeyError。"""
    model = find_model(key)
    if model is None:
        raise KeyError(f"未知检测模型: {key}，可选值: {', '.join(sorted(_BY_KEY))}")
    return model


def find_model(key: str) -> Optional[ModelSpec]:
    return _BY_KEY.get(_LEGACY_KEYS.get(key, key))


def circle_fit_models() -> List[ModelSpec]:
    """返回适用于 IBVS 的拟合圆类模型。"""
    return [m for m in all_models() if m.shape is ResultShape.CIRCLE_FIT]
