"""带批次与工件身份的业务端口数据。"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

@dataclass
class PickedWorkpiece:
    batch_id: str
    piece_name: str
    center_tool: np.ndarray
    holes_tool: np.ndarray
    radius_mm: float

@dataclass
class PickedUVWorkpiece:
    batch_id: str
    piece_name: str
    center_uv: np.ndarray
    holes_uv: np.ndarray
    radius_px: float

@dataclass
class PlacementResult:
    batch_id: str
    piece_name: str
    aligned: bool
    released: bool
    loader_clear: bool
