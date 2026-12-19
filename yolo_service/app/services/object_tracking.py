"""螺孔/螺栓检测结果解析与旧版极角追踪。"""

from __future__ import annotations

import math
from contextlib import nullcontext

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.core.timing import StageTimings
from app.services.detection import class_ids_by_name, fit_circle, parse_holes
from app.services.tracking import HoleTracker, TrackerRegistry


def track_class_ids(names, hole_size: int) -> dict[str, int]:
    by_name = class_ids_by_name(names)
    hole, bolt = f"hole{hole_size}", f"bolt{hole_size}"
    if hole not in by_name or bolt not in by_name:
        raise ValueError(f"追踪模型必须包含 {hole} 和 {bolt} 两个类别")
    return {hole: by_name[hole], bolt: by_name[bolt]}


def parse_track_objects(
    result, conf: float, *, hole_size: int = 11, timings: StageTimings | None = None,
) -> list[dict]:
    """按类别名解析，跨类别重叠框只保留置信度最高者，避免同一孔重复编号。"""
    measure = timings.measure if timings is not None else nullcontext
    with measure("detection_parse_ms"):
        objects = []
        for kind, class_id in track_class_ids(result.names, hole_size).items():
            detections, _ = parse_holes(result, conf, class_id=class_id)
            objects.extend({**det, "kind": kind} for det in detections)

    with measure("detection_dedup_ms"):
        kept = []
        for obj in sorted(objects, key=lambda item: item["conf"], reverse=True):
            if not all(math.isfinite(obj[k]) for k in ("conf", "x1", "y1", "x2", "y2")):
                continue
            if obj["x2"] <= obj["x1"] or obj["y2"] <= obj["y1"]:
                continue
            if not any(_box_iou(obj, other) >= 0.5 for other in kept):
                kept.append(obj)
    return kept


def _box_iou(a: dict, b: dict) -> float:
    intersection = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"])) * max(
        0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
    )
    area_a = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
    area_b = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
    return intersection / (area_a + area_b - intersection)


class BoltAssistedHoleTracker(HoleTracker):
    """两类共享几何身份；bolt 仅在内部关联，不作为活动 hole 返回。

    类别转换不创建新编号。短时丢失沿用旧类别；重新检出 hole 可恢复原编号，
    不把单帧 bolt 分类永久锁定为已完成。无观测也计入连续漏检次数。
    """

    def __init__(self, max_angle_diff: float = 15.0, max_missed_frames: int = 3):
        super().__init__(max_angle_diff, max_missed_frames)
        self._has_fitted_center = False

    def reset(self) -> None:
        super().reset()
        self._has_fitted_center = False

    def update_frame(
        self, objects: list[dict], image_w: int, image_h: int
    ) -> tuple[list[dict], dict | None]:
        # bolt 与 hole 均位于孔环上，hole 数量减少后仍可联合拟合。
        cx, cy, radius = fit_circle([[o["center_x"], o["center_y"]] for o in objects])
        circle = None
        if cx is not None:
            circle = {"circle_center_x": cx, "circle_center_y": cy, "radius": radius}
            if not self._has_fitted_center:
                # 首次有效拟合时，将稀疏首帧的旧轨迹转到真正的孔环参考系。
                for track in self._tracks.values():
                    track["angle"] = math.degrees(math.atan2(
                        track["center_y"] - cy, track["center_x"] - cx
                    )) % 360.0
            self._has_fitted_center = True
        else:
            cx = self._center_x if self._center_x is not None else image_w / 2.0
            cy = self._center_y if self._center_y is not None else image_h / 2.0

        tracked = self.update(objects, cx, cy)
        if circle is None:
            visible = [hole for hole in tracked if not hole["missing"]]
            if visible:
                # 保持原接口无法拟合圆时只返回最近孔的约定，但内部更新全部轨迹。
                tracked = [min(visible, key=lambda h: (
                    (h["center_x"] - image_w / 2.0) ** 2
                    + (h["center_y"] - image_h / 2.0) ** 2
                ))]
        return tracked, circle

    def _build_observations(self, holes, center_x, center_y):
        observations = super()._build_observations(holes, center_x, center_y)
        for observation, hole in zip(observations, holes):
            observation["kind"] = hole["kind"]
        return observations

    @staticmethod
    def _track_from_obs(obs):
        return {**HoleTracker._track_from_obs(obs), "kind": obs["kind"]}

    def _assign(self, cost: np.ndarray):
        # 门控在求解前生效；每条轨迹有未匹配选项，避免被迫关联到相邻孔。
        n_tracks, n_obs = cost.shape
        unmatched_cost = (n_tracks + 1) * (self._max_angle_diff + 1.0)
        gated = np.full((n_tracks, n_obs + n_tracks), unmatched_cost)
        gated[:, :n_obs] = np.where(
            cost <= self._max_angle_diff, cost, unmatched_cost * 2
        )
        row, col = linear_sum_assignment(gated)
        real = col < n_obs
        return row[real], col[real]

    def _snapshot(self):
        return [hole for hole in super()._snapshot()
                if self._tracks[hole["hole_id"]]["kind"] == "hole11"]


# 与原单类别追踪器隔离；namespace/session_id 的使用方式保持不变。
object_tracker_registry = TrackerRegistry(BoltAssistedHoleTracker)
