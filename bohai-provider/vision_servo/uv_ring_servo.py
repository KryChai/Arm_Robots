"""四点、六点和全部孔共用的 UV 视觉伺服与放置。

控制特征为持件和底座的圆心差及 k 组对应孔方向角差。
四点 k=1，六点 k=2，全部孔 k=N；雅可比维数为 (2+k)×3。
三者只控制基坐标 X/Y/yaw，完整孔阵用于循环对应与最终逐孔复核。

不把检测点映射到工作平面。真机在底座上方用同一张图像重新检测持件和
底座；仿真场景使用 phase1_pick_uv.py 写出的图像 UV 参考。控制雅可比由
小幅安全探测在线估计，旋转增量通过轴角旋转矩阵合成。
"""
from __future__ import annotations

if __name__ == "__main__":
    from run_logging import enable_run_logging
    enable_run_logging(__file__)

import argparse
import time
from loader_app.telemetry import add_telemetry_arguments, start_telemetry, finish_telemetry, record_error
import json
import math
import signal
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from parameters import common as COMMON, six_point as PARAMS
from parameters.build import add_position_preset_arguments, default_paths, workspace, validate_tuning

from loader_app.pick_uv import select_ring_points, validate_pick_reference
from loader_app.core.exceptions import ConfigError, ServiceError  # noqa: E402
from loader_app.core.types import CameraKind, Pose  # noqa: E402
from loader_app.geometry import rotation, wrap  # noqa: E402
from loader_app.profile import (  # noqa: E402
    positive,
    validate_path,
    validate_policy,
    vec,
    waypoint_pose,
)
from loader_app.services.model_registry import ResultShape, get_model  # noqa: E402
from loader_app.reporting import UVRingReport, compare_uv_holes, save_uv_hole_comparison
from loader_app.session import ALL_ACTIONS, STEPS, LoaderSession, ring_data  # noqa: E402


@dataclass
class UVRing:
    """图像像素坐标中的圆环，不包含任何工作平面坐标。"""

    center: np.ndarray
    holes: np.ndarray
    radius: float
    residual: float



def _wrap_array(values: np.ndarray) -> np.ndarray:
    return (values + math.pi) % (2.0 * math.pi) - math.pi


def _fit_circle_uv(points: np.ndarray) -> tuple[np.ndarray, float, float]:
    """仅在 UV 图像坐标中做代数圆拟合，返回中心、半径和最大径向残差。"""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.isfinite(pts).all():
        raise ServiceError("图像孔位不足或包含无效 UV 坐标，不能拟合圆心")
    mean = pts.mean(axis=0)
    shifted = pts - mean
    design = np.column_stack((2.0 * shifted, np.ones(len(pts))))
    coeff, _, rank, _ = np.linalg.lstsq(design, np.sum(shifted * shifted, axis=1), rcond=None)
    if rank < 3:
        raise ServiceError("图像孔位近似共线，不能拟合 UV 圆心")
    squared_radius = float(np.dot(coeff[:2], coeff[:2]) + coeff[2])
    if not math.isfinite(squared_radius) or squared_radius <= 0:
        raise ServiceError("图像 UV 圆拟合半径无效")
    center = mean + coeff[:2]
    radius = math.sqrt(squared_radius)
    residual = float(np.max(np.abs(np.linalg.norm(pts - center, axis=1) - radius)))
    return center, radius, residual


def _uv_ring_from_result(result, expected_holes: int, width: int, height: int,
                         min_holes: int | None = None, policy=None) -> UVRing:
    """将检测服务的圆心和孔位直接整理为 image_uv / pixel。"""
    points = np.asarray([d.center for d in result.detections], dtype=float)
    minimum = expected_holes if min_holes is None else int(min_holes)
    trimmed = False
    if points.ndim == 2 and points.shape[1] == 2 and len(points) > expected_holes:
        # 服务端偶尔多检出一个孔：按圆环一致性剔除多余点，而不是整帧作废。
        if policy is None:
            raise ServiceError(
                f"圆环识别应返回 {minimum}~{expected_holes} 个有效孔位，实际坐标形状为 {points.shape}"
            )
        points = select_ring_points(points, expected_holes, policy)
        trimmed = True
    if (points.ndim != 2 or points.shape[1] != 2
            or not minimum <= len(points) <= expected_holes or not np.isfinite(points).all()):
        raise ServiceError(
            f"圆环识别应返回 {minimum}~{expected_holes} 个有效孔位，实际坐标形状为 {points.shape}"
        )
    if np.any(points[:, 0] < 0) or np.any(points[:, 0] >= width) or \
            np.any(points[:, 1] < 0) or np.any(points[:, 1] >= height):
        raise ServiceError("检测孔位落在图像边界之外")

    fitted_center, fitted_radius, residual = _fit_circle_uv(points)
    if result.circle is not None and not trimmed:
        center = np.asarray(result.circle.center, dtype=float)
        radius = float(result.circle.radius)
        if center.shape != (2,) or not np.isfinite(center).all() or not math.isfinite(radius) or radius <= 0:
            raise ServiceError("检测服务返回无效的图像拟合圆")
        # 数据接口的拟合圆心优先；孔位自身的拟合仍用于质量诊断。
    else:
        center, radius = fitted_center, fitted_radius

    if not (0 <= center[0] < width and 0 <= center[1] < height):
        raise ServiceError("拟合圆心落在图像边界之外")
    order = np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))
    return UVRing(center, points[order], radius, residual)


def _uv_ring_from_reference(payload: dict, expected_holes: int, width: int, height: int) -> UVRing:
    center = np.asarray(payload.get("ring_center_uv"), dtype=float)
    holes = np.asarray(payload.get("holes_uv"), dtype=float)
    if center.shape != (2,) or holes.shape != (expected_holes, 2):
        raise ConfigError("第一阶段 UV 参考中的圆心或孔位数量不匹配")
    if not np.isfinite(center).all() or not np.isfinite(holes).all():
        raise ConfigError("第一阶段 UV 参考含无效坐标")
    if np.any(center < [0, 0]) or center[0] >= width or center[1] >= height or \
            np.any(holes[:, 0] < 0) or np.any(holes[:, 0] >= width) or \
            np.any(holes[:, 1] < 0) or np.any(holes[:, 1] >= height):
        raise ConfigError("第一阶段 UV 参考超出当前图像范围")
    center_fit, radius, residual = _fit_circle_uv(holes)
    # 第一阶段保存的检测圆心是 P1；不以工作平面重算或替换它。
    del center_fit
    order = np.argsort(np.arctan2(holes[:, 1] - center[1], holes[:, 0] - center[0]))
    return UVRing(center, holes[order], radius, residual)


class UVRingServoSession(LoaderSession):
    """复用原有持件/转运/下降/释放状态机，只替换放置检测与伺服算法。"""

    POINTS = 6
    KEY = "uv_six_point"
    TUNING = PARAMS

    def record(self, event, **values):
        if event.startswith("uv_six_point"):
            event = self.KEY + event[len("uv_six_point"):]
        if event.startswith(self.KEY):
            values.setdefault("controller", str(self.POINTS))
            values.setdefault("feature_dimension", 2 + len(self._reference_hole_indices()))
        return super().record(event, **values)

    def __init__(self, *args, reference_path: Path | None = None,
                 save_plot: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference_path = reference_path.resolve() if reference_path else None
        self.reference_payload: dict | None = None
        self.reference_ring: UVRing | None = None
        self.source_ring: UVRing | None = None
        self._base_holes_ordered: np.ndarray | None = None
        self.tuning = self.TUNING
        self.key = self.KEY
        stored = self.data.get("uv_servo_points")
        if stored is not None and stored != self.POINTS:
            raise ConfigError("会话已绑定另一种 UV 控制器，请使用新会话")
        self.save_plot_requested = bool(save_plot and self.context.is_virtual)
        self.reporter: UVRingReport | None = None
        self.auto_level_destination_enabled = self.POINTS == 6

    def _save_simulation_plot(self, frame, points, error, iteration, policy, pose):
        if not self.save_plot_requested:
            return
        try:
            if self.reporter is None:
                self.reporter = UVRingReport(self.report_dir / f"{self.key}_visualization.png")
            self.reporter.update(frame, points, error, iteration, policy, pose,
                                 save=bool(frame.path))
            self.data.setdefault(self.key, {})["visualization_png"] = str(self.reporter.output_path)
        except Exception as exc:
            self.save_plot_requested = False
            self.context.log(f"多特征仿真图保存失败，伺服流程继续：{exc}", level="WARNING")

    def _report_final_holes(self, frame, ring, ordered_holes, iteration, angle_errors_deg):
        report = compare_uv_holes(self.source_ring, ring, ordered_holes)
        report.update(controller=str(self.POINTS), iteration=iteration, image=frame.path, frame_timestamp=frame.timestamp,
                      servo_angle_errors_deg=angle_errors_deg.tolist(),
                      source_origin=self.data[self.key].get("source_origin"))
        try:
            report.update(save_uv_hole_comparison(self.report_dir, frame.image, report, prefix=self.key))
        except (OSError, ServiceError) as exc:
            report["artifact_error"] = str(exc)
            self.context.log(f"多特征逐孔报告文件保存失败：{exc}", level="WARNING")
        self.data[self.key]["hole_comparison"] = report
        self.record("uv_six_point_hole_comparison", persist=False, **report)
        self.context.log(f"[逐孔对比] {len(report['holes'])} 孔，缩放={report['scale']:.5f}，"
                         f"RMS={report['rms_error_px']:.3f}px，最大={report['max_error_px']:.3f}px")

    def validate_step(self, step):
        validate_tuning(self.tuning)
        if step not in ALL_ACTIONS:
            raise ConfigError(f"未知步骤: {step}")
        if step in {"pose", "capture_pick", "capture_base"}:
            if not self.context.is_virtual and step.startswith("capture") and \
                    self.context.settings.usb_camera.device_index < 0:
                raise ConfigError("相机序号不能小于 0")
            return

        real = not self.context.is_virtual
        p = self.piece
        if real and self.config.simulation:
            raise ConfigError("真机不能使用 simulation=true 的配置")
        if self.context.is_virtual and not self.config.simulation:
            raise ConfigError("离线模式需要 simulation=true 的投影场景")
        if real and not self.context.settings.robot.use_active_tcp:
            raise ConfigError("上料臂必须使用实际工具 TCP")
        if real and self.context.settings.usb_camera.device_index < 0:
            raise ConfigError("相机序号不能小于 0")

        if self._destination_levelling():
            if real and (not self.level_config.data['base_ellipse_endpoint']
                         or not self.level_config.data['base_ring_radius_mm']):
                raise ConfigError("六点放置调平需要底座椭圆接口和实测孔圈半径")
            if step == "transfer" and any(w.joints for w in p.transfer_path):
                raise ConfigError("自动调平后搬运需使用 TCP 示教路径")
        if p.expected_holes < 3:
            raise ConfigError("请填写实际圆环孔数（至少 3）")
        if self.context.is_virtual:
            for attr in ("radius_mm", "ring_tolerance_mm"):
                positive(getattr(p, attr), attr)
        validate_policy(p.alignment)
        if p.pick_model == p.base_model:
            raise ConfigError("工件识别模型与底座识别模型必须不同，才能分开取得 P1/P2/P3 和 P4/P5/P6")
        for model_key in (p.base_model, p.pick_model):
            try:
                model = get_model(model_key)
            except KeyError as exc:
                raise ConfigError("工件和底座都必须配置圆环孔位模型") from exc
            if model.shape is not ResultShape.CIRCLE_FIT:
                raise ConfigError("工件和底座模型都必须返回全部孔位及拟合圆")

        pick_cal, place_cal = p.pick_calibration, p.place_calibration
        if min(pick_cal.image_width, pick_cal.image_height,
               place_cal.image_width, place_cal.image_height) < 1:
            raise ConfigError("取料/放料图像分辨率必须有效")
        if (pick_cal.image_width, pick_cal.image_height) != \
                (place_cal.image_width, place_cal.image_height):
            raise ConfigError("第一阶段 UV 参考与第二阶段必须使用相同的相机图像分辨率")
        if real:
            vec(place_cal.expected_tcp_offset, 6, "放料相机标定时的实际 TCP 偏移")
        else:
            # 虚拟相机用配置的投影场景合成图像；控制器本身仍只读取 UV 点。
            from loader_app.profile import validate_calibration
            validate_calibration(place_cal, False)

        if step == "transfer":
            validate_path(p.transfer_path)
            if not math.isfinite(p.place_contact_z_mm) or \
                    waypoint_pose(p.transfer_path[-1])[2] <= p.place_contact_z_mm:
                raise ConfigError("底座观察位必须高于放置接触高度")
        elif step == "retreat":
            validate_path(p.loader_retreat_path)
        elif step not in {"detect_base", "align_place", "descend_place", "magnet_off", "lift_place"}:
            # place 模块不承担第一阶段的动作，也不接受跨模块的旧 pick 步骤。
            raise ConfigError(f"第二阶段不支持步骤: {step}")

        if step in {"descend_place", "magnet_off", "lift_place"} and \
                not math.isfinite(p.place_contact_z_mm):
            raise ConfigError("放置接触高度无效")
        if p.magnetic_do < 0 or p.payload_loaded < -1 or p.payload_empty < -1:
            raise ConfigError("磁吸 IO 或负载编号无效")

    def _run_step(self, step):
        if not getattr(self, "_configuration_recorded", False):
            self.record("uv_six_point_configuration", update_pose=False,
                        tuning={k: v for k, v in vars(self.tuning).items() if k.isupper()},
                        reference_hole_indices=self._reference_hole_indices().tolist(),
                        controlled_dof=["X", "Y", "yaw"],
                        correspondence="cyclic local branch; no absolute semantic hole identity")
            self._configuration_recorded = True
        stored = self.data.get("uv_servo_points")
        if stored is not None and stored != self.POINTS:
            raise ServiceError("会话已选择另一种 UV 控制器，请创建新会话")
        if step in {s[0] for s in STEPS[6:]}:
            self.data["uv_servo_points"] = self.POINTS
        # 在 run_module 持有会话互斥锁时完成相机/识别服务预检，再进入原状态机。
        if not self.context.is_virtual and step in {
            "transfer", "detect_base", "align_place", "descend_place",
        }:
            self.preflight()
        return super()._run_step(step)

    def load_uv_reference(self, path: Path | None = None) -> Path:
        """读取第一阶段 artifact；自动模式从同一会话事件中查找。"""
        selected = path.resolve() if path else self.reference_path
        if selected is None:
            for event in reversed(self.data.get("events", [])):
                if event.get("event") == "pick_uv_artifacts_saved" and event.get("uv_reference_json"):
                    selected = Path(event["uv_reference_json"]).expanduser()
                    if not selected.is_absolute():
                        selected = self.session_path.parent / selected
                    selected = selected.resolve()
                    break
        if selected is None or not selected.is_file():
            raise ConfigError(
                "找不到第一阶段 UV 参考；请使用 phase1_pick_uv.py 完成取件，或通过 --reference 指定 JSON"
            )
        try:
            payload = json.loads(selected.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"第一阶段 UV 参考读取失败: {exc}") from exc
        validate_pick_reference(payload, self.piece, self.data, self.context.mode.value)
        self.reference_ring = _uv_ring_from_reference(
            payload, self.piece.expected_holes,
            self.piece.place_calibration.image_width, self.piece.place_calibration.image_height,
        )
        pose_values = vec(payload.get("robot_pose_at_capture"), 6, "第一阶段 UV 拍摄位姿")
        aligned_values = self.data.get("pick_aligned_pose")
        if aligned_values is not None:
            self.check_pose(Pose.from_sequence(pose_values), Pose.from_sequence(aligned_values))

        self.reference_path = selected
        self.reference_payload = payload
        self.data["uv_reference_json"] = str(selected)
        return selected

    def _filter_result(self, result, confidence: float):
        result.detections = [
            detection for detection in result.detections
            if detection.confidence >= confidence and
            np.isfinite([detection.center_x, detection.center_y, detection.confidence]).all()
        ]
        return result

    def _capture_direct_rings(self, robot, *, include_held_part: bool):
        """同一相机帧分别检测底座和（首次）已磁吸工件，全部保留在 UV。"""
        p = self.piece
        place_cal = p.place_calibration
        pose = robot.get_tcp_pose()
        if self.context.is_virtual:
            frame, base_result, pose = self.vision.observe(p, "place", robot)
            self.save_image(frame, f"phase2_{self.POINTS}")
            base_result = self._filter_result(base_result, p.alignment.confidence)
            base_ring = _uv_ring_from_result(
                base_result, p.expected_holes, frame.width, frame.height,
                min_holes=p.min_required_holes, policy=p.pick_uv,
            )
            source_ring = self.reference_ring if include_held_part else None
            if include_held_part and source_ring is None:
                raise ConfigError("虚拟第二阶段缺少第一阶段 UV 工件参考")
            return frame, base_result, pose, base_ring, source_ring

        actual_offset = np.asarray(robot.get_tcp_offset(), dtype=float)
        if not np.allclose(actual_offset, place_cal.expected_tcp_offset, atol=1e-6, rtol=0):
            raise ConfigError("当前实际 TCP 与第一/第二阶段 UV 坐标使用的工具配置不一致")
        frame = self.context.get_camera(
            CameraKind.USB,
            image_size=(place_cal.image_width, place_cal.image_height),
        ).capture(save=False, tag="phase2_six_point")
        self.save_image(frame, f"phase2_{self.POINTS}")
        if (frame.width, frame.height) != (place_cal.image_width, place_cal.image_height):
            raise ServiceError("相机实际分辨率与第一阶段 UV 参考不一致")

        base_result = self._filter_result(
            self.detect_image(p.base_model, frame, p.alignment.confidence),
            p.alignment.confidence,
        )
        base_ring = _uv_ring_from_result(
            base_result, p.expected_holes, frame.width, frame.height,
            min_holes=p.min_required_holes, policy=p.pick_uv,
        )

        source_ring = None
        if include_held_part:
            if self.reference_ring is not None:
                # 优先使用第一阶段冻结的盖板 UV 参考；真机上持件背面常不可再检测。
                source_ring = self.reference_ring
            else:
                source_result = self._filter_result(
                    self.detect_image(p.pick_model, frame, p.pickup.confidence),
                    p.pickup.confidence,
                )
                source_ring = _uv_ring_from_result(
                    source_result, p.expected_holes, frame.width, frame.height,
                    min_holes=p.min_required_holes, policy=p.pick_uv,
                )
        return frame, base_result, pose, base_ring, source_ring

    def _remember_source_ring(self, ring: UVRing, source: str):
        self.source_ring = ring
        self.data[self.key] = {
            "coordinate_frame": "image_uv",
            "coordinate_unit": "pixel",
            "reference_json": str(self.reference_path) if self.reference_path else None,
            "source_origin": source,
            "source_ring": ring_data(ring),
        }

    def _restore_source_ring(self):
        if self.source_ring is not None:
            return
        saved = self.data.get(self.key, {})
        source = saved.get("source_ring") if isinstance(saved, dict) else None
        if source:
            center = np.asarray(source.get("center"), dtype=float)
            holes = np.asarray(source.get("holes"), dtype=float)
            radius = float(source.get("radius", 0.0))
            residual = float(source.get("residual", 0.0))
            if center.shape == (2,) and holes.shape == (self.piece.expected_holes, 2) and \
                    np.isfinite(center).all() and np.isfinite(holes).all() and \
                    np.isfinite([radius, residual]).all() and radius > 0 and residual >= 0:
                order = np.argsort(np.arctan2(holes[:, 1] - center[1], holes[:, 0] - center[0]))
                self.source_ring = UVRing(
                    center, holes[order], radius, residual,
                )

    def observe_ring(self, piece, stage, robot):
        if stage != "place":
            raise ServiceError("第二阶段 UV 入口只接受底座图像观测")
        self._restore_source_ring()
        include_held_part = self.source_ring is None
        error = None
        for attempt in range(piece.alignment.detection_retries + 1):
            self.context.raise_if_cancelled()
            started=time.monotonic()
            try:
                frame, result, pose, ring, source_ring = self._capture_direct_rings(
                    robot, include_held_part=include_held_part
                )
                self.record("ring_observed",persist=False,update_pose=False,observation_stage="place",
                    center_uv=ring.center.tolist(),holes_uv=ring.holes.tolist(),radius_px=ring.radius,
                    fit_residual_px=ring.residual,hole_count=len(ring.holes),pose=pose.as_list(),
                    confidence=min((d.confidence for d in result.detections),default=None),
                    image=frame.path,frame_timestamp=frame.timestamp,model=result.task,
                    backend_response=result.raw,duration_s=time.monotonic()-started,attempt=attempt+1)
                self.data["last_place_ring"] = ring_data(ring)
                self.data["last_place_observation_pose"] = pose.as_list()
                if source_ring is not None:
                    origin = "phase1_uv_reference_virtual" if self.context.is_virtual else \
                        "held_workpiece_live_uv_at_base_observation"
                    self._remember_source_ring(source_ring, origin)
                preview_points = [ring.center, *ring.holes]
                self.preview(
                    "detect_base", frame, preview_points,
                    f"{piece.name} 底座 UV 圆环识别",
                )
                return frame, result, pose, ring
            except ServiceError as exc:
                error = exc
                self.record("detection_failed",update_pose=False,observation_stage="place",
                    attempt=attempt+1,duration_s=time.monotonic()-started,error=str(exc))
                self.context.log(f"[识别] place 第 {attempt+1}/{piece.alignment.detection_retries+1} 次失败：{exc}",level="WARNING")
                self.context.wait(0 if self.context.is_virtual else piece.alignment.settle_s)
        raise ServiceError(f"UV 圆环观测重试失败: {error}")

    def _source_features(self) -> tuple[np.ndarray, np.ndarray]:
        self._restore_source_ring()
        if self.source_ring is None:
            raise ServiceError("没有冻结的工件 UV 参考；必须先在底座上方识别工件与底座")
        if len(self.source_ring.holes) != self.piece.expected_holes:
            raise ServiceError("冻结的工件 UV 孔数与当前工件配置不一致")
        # 圆周排序后选首孔及尽可能接近对径的孔，提高方向约束的角度基线。
        indices = self._reference_hole_indices()
        return self.source_ring.center, self.source_ring.holes[indices]

    def _reference_hole_indices(self) -> np.ndarray:
        count = self.piece.expected_holes
        if count < 3:
            raise ServiceError("多特征伺服至少需要三个圆周孔位")
        return np.array([0, count // 2], dtype=int)

    def _order_target_holes(
        self,
        ring: UVRing,
        previous: np.ndarray | None,
        source_center: np.ndarray,
        source_holes: np.ndarray,
    ) -> np.ndarray:
        holes = np.asarray(ring.holes, dtype=float)
        if previous is not None:
            if previous.shape != holes.shape:
                raise ServiceError("底座孔位数量变化，不能维持多特征对应关系")
            candidates = [np.roll(holes, -shift, axis=0) for shift in range(len(holes))]
            costs = [float(np.sum(np.linalg.norm(candidate - previous, axis=1)))
                     for candidate in candidates]
            ordered = candidates[int(np.argmin(costs))]
            # 关联跳变超过孔间距的一半时说明检测顺序/身份不可靠。
            spacing = min(
                float(np.linalg.norm(holes[i] - holes[(i + 1) % len(holes)]))
                for i in range(len(holes))
            )
            if np.max(np.linalg.norm(ordered - previous, axis=1)) >= self.tuning.ASSOCIATION_SPACING_FRACTION * spacing:
                raise ServiceError("底座孔位跨帧对应发生歧义，停止 UV 伺服")
            return ordered

        source_vectors = source_holes - source_center
        source_angles = np.arctan2(source_vectors[:, 1], source_vectors[:, 0])
        candidates = [np.roll(holes, -shift, axis=0) for shift in range(len(holes))]
        angle_costs = []
        for candidate in candidates:
            candidate_angles = np.arctan2(
                candidate[:, 1] - ring.center[1], candidate[:, 0] - ring.center[0]
            )
            angle_errors = _wrap_array(
                candidate_angles[self._reference_hole_indices()] - source_angles
            )
            angle_costs.append(float(np.dot(angle_errors, angle_errors)))
        return candidates[int(np.argmin(angle_costs))]

    def _feature(
        self,
        source_center: np.ndarray,
        source_holes: np.ndarray,
        base_ring: UVRing,
        ordered_base_holes: np.ndarray,
    ) -> np.ndarray:
        indices = self._reference_hole_indices()
        source_vectors = source_holes - source_center
        target_vectors = ordered_base_holes[indices] - base_ring.center
        if np.any(np.linalg.norm(source_vectors, axis=1) < 1e-8) or \
                np.any(np.linalg.norm(target_vectors, axis=1) < 1e-8):
            raise ServiceError("多特征伺服的圆心/孔方向退化")
        source_angles = np.arctan2(source_vectors[:, 1], source_vectors[:, 0])
        target_angles = np.arctan2(target_vectors[:, 1], target_vectors[:, 0])
        # 两个点对分别提供 angle(P5-P4)-angle(P2-P1) 与
        # angle(P6-P4)-angle(P3-P1)，避免像素半径差进入方向误差。
        angle_errors = _wrap_array(target_angles - source_angles)
        return np.concatenate((source_center - base_ring.center, angle_errors))

    @staticmethod
    def _normalized_feature(error: np.ndarray, policy) -> np.ndarray:
        scale = np.r_[np.full(2, policy.position_px),
                      np.full(len(error) - 2, math.radians(policy.angle_deg))]
        return np.asarray(error, dtype=float) / scale

    @staticmethod
    def _feature_difference(after: np.ndarray, before: np.ndarray) -> np.ndarray:
        delta = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
        delta[2:] = _wrap_array(delta[2:])
        return delta

    def _observe_with_association(
        self,
        robot,
        previous_holes: np.ndarray | None,
        source_center: np.ndarray,
        source_holes: np.ndarray,
    ) -> tuple[object, object, Pose, UVRing, np.ndarray, np.ndarray]:
        frame, result, pose, ring = self.observe_ring(self.piece, "place", robot)
        ordered = self._order_target_holes(ring, previous_holes, source_center, source_holes)
        self._base_holes_ordered = ordered.copy()
        error = self._feature(source_center, source_holes, ring, ordered)
        return frame, result, pose, ring, ordered, error

    def _restore_probe_pose(self, robot, baseline: Pose, policy):
        self.context.raise_if_cancelled()
        started = time.monotonic()
        self.record("motion_started", persist=False, pose=None, target_pose=baseline.as_list(),
                    motion_kind="six_point_probe_return")
        robot.move_tcp_joint(baseline, speed=self.tuning.PROBE_RETURN_SPEED, acc=self.tuning.PROBE_RETURN_ACC, block=True)
        actual = robot.get_tcp_pose()
        self.check_pose(actual, baseline)
        self.record("motion_completed", persist=False, actual_pose=actual.as_list(), target_pose=baseline.as_list(),
                    duration_s=time.monotonic()-started, motion_kind="six_point_probe_return")
        self.context.wait(0 if self.context.is_virtual else policy.settle_s)

    def _estimate_image_jacobian(
        self,
        robot,
        start: Pose,
        baseline_error: np.ndarray,
        source_center: np.ndarray,
        source_holes: np.ndarray,
        baseline_holes: np.ndarray,
        policy,
    ) -> np.ndarray:
        """以受限的 +X/+Y/+yaw 探测估计所选视觉误差对 [mm, mm, deg] 的响应。"""
        action_units = np.array([policy.max_step_mm, policy.max_step_mm,
                                 policy.max_step_deg], dtype=float)
        probes = np.array([
            min(self.tuning.PROBE_XY_MM, policy.max_step_mm),
            min(self.tuning.PROBE_XY_MM, policy.max_step_mm),
            min(self.tuning.PROBE_YAW_DEG, policy.max_step_deg),
        ], dtype=float)
        if np.any(probes <= 0) or not np.isfinite(probes).all():
            raise ServiceError("UV 雅可比探测步长无效")

        j = np.zeros((len(baseline_error), 3), dtype=float)
        current_holes = baseline_holes.copy()
        measured_actions = np.zeros((3, 3))
        for axis, amount in enumerate(probes):
            self.context.raise_if_cancelled()
            delta = np.zeros(3, dtype=float)
            delta[axis] = amount
            probe_error = None
            probe_holes = current_holes
            before_pose = robot.get_tcp_pose()
            try:
                self.guarded_delta(robot, start, delta, policy)
                probe_frame, _, probe_pose, _, probe_holes, probe_error = self._observe_with_association(
                    robot, current_holes, source_center, source_holes
                )
                self.save_keyframe(probe_frame, f"jacobian_probe_{axis}")
                actual_action = self._actual_servo_action(before_pose, probe_pose)
            finally:
                # 无论检测失败或正常完成，都把探测位移退回安全观察位。
                if not self.context.cancelled:
                    self._restore_probe_pose(robot, start, policy)

            if probe_error is None:
                raise ServiceError("UV 雅可比探测未得到图像误差")
            feature_delta = self._normalized_feature(
                self._feature_difference(probe_error, baseline_error), policy
            )
            j[:, axis] = feature_delta
            measured_actions[:, axis] = actual_action / action_units
            self.record("uv_six_point_jacobian_probe", persist=False,
                        delta_mm_deg=delta.tolist(), actual_delta_mm_deg=actual_action.tolist(),
                        feature_delta_normalized=feature_delta.tolist(),
                        feature_response_column=j[:, axis].tolist())

            # 回到基准姿态后再观测一次，更新孔位关联，避免把机器人回差当成目标运动。
            returned_frame, _, _, _, current_holes, baseline_error = self._observe_with_association(
                robot, probe_holes, source_center, source_holes
            )
            self.save_keyframe(returned_frame, f"jacobian_return_{axis}")

        if (np.linalg.matrix_rank(measured_actions) < 3
                or np.linalg.cond(measured_actions) > self.tuning.JACOBIAN_CONDITION_MAX):
            raise ServiceError("实际探测动作缺乏三个独立方向，不能初始化 UV 雅可比")
        j = np.linalg.solve(measured_actions.T, j.T).T
        if not np.isfinite(j).all() or np.linalg.matrix_rank(j) < 3:
            raise ServiceError("实测 UV 雅可比退化，不能安全求解多特征伺服增量")
        condition = float(np.linalg.cond(j))
        if not math.isfinite(condition) or condition > self.tuning.JACOBIAN_CONDITION_MAX:
            raise ServiceError(f"实测 UV 雅可比病态（条件数 {condition:.2g}）")
        self.record(
            "uv_six_point_jacobian_initialized",
            jacobian_normalized=j.tolist(),
            probe_mm_deg=probes.tolist(), actual_probe_actions_normalized=measured_actions.tolist(),
            condition_number=condition,
            jacobian_condition=condition,
        )
        self.context.log(f"[放置雅可比] 初始化完成，条件数={condition:.3g}")
        return j

    def _solve_step(self, jacobian: np.ndarray, error: np.ndarray, policy) -> np.ndarray:
        normalized_error = self._normalized_feature(error, policy)
        if not np.isfinite(normalized_error).all() or np.linalg.matrix_rank(jacobian) < 3:
            raise ServiceError("伺服误差或 UV 雅可比无效")
        gain = policy.gain_min + (policy.gain_max - policy.gain_min) * \
            np.linalg.norm(normalized_error) / (np.linalg.norm(normalized_error) + self.tuning.GAIN_ERROR_SCALE)
        damped = jacobian.T @ jacobian + policy.damping * np.eye(3)
        action_normalized = -gain * np.linalg.solve(damped, jacobian.T @ normalized_error)
        action_units = np.array([policy.max_step_mm, policy.max_step_mm,
                                 policy.max_step_deg], dtype=float)
        delta = action_normalized * action_units
        xy_norm = float(np.linalg.norm(delta[:2]))
        requested_yaw=float(delta[2])
        if xy_norm > policy.max_step_mm:
            delta[:2] *= policy.max_step_mm / xy_norm
        delta[2] = float(np.clip(delta[2], -policy.max_step_deg, policy.max_step_deg))
        if not np.isfinite(delta).all():
            raise ServiceError("UV 多特征伺服计算出无效动作")
        self._last_control_metrics=dict(effective_gain=float(gain),requested_step_mm=xy_norm,
            requested_yaw_deg=requested_yaw,
            step_limited=xy_norm>policy.max_step_mm or abs(requested_yaw)>policy.max_step_deg)
        return delta

    def _actual_planar_action(self, previous: Pose, current: Pose) -> np.ndarray:
        relative = rotation(current) @ rotation(previous).T
        yaw_rad = math.atan2(float(relative[1, 0]), float(relative[0, 0]))
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        expected_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        if np.linalg.norm(relative - expected_yaw, ord="fro") > math.radians(self.tuning.PLANAR_RESIDUAL_TOL_DEG):
            raise ServiceError("伺服动作引入了明显的非平面姿态变化，不能更新 UV 雅可比")
        return np.array([current.x - previous.x, current.y - previous.y,
                         math.degrees(yaw_rad)], dtype=float)

    def _destination_levelling(self):
        enabled = getattr(self, "auto_level_destination_enabled", getattr(self, "POINTS", None) == 6)
        return bool(enabled) and getattr(self, "level_config", None) is not None

    def _levelled_yaw_axis(self):
        result = self.data.get('auto_level_destination', {})
        if result.get('status') != 'ready' or result.get('signature') != self.level_config.signature:
            raise ServiceError('缺少当前配置的放置调平结果')
        return -rotation(Pose.from_sequence(result['levelled_pose'])) @ self.level_config.camera_rotation[:, 2]

    def servo_target(self, current, delta):
        target = super().servo_target(current, delta)
        if self._destination_levelling():
            spin = cv2.Rodrigues(self._levelled_yaw_axis() * math.radians(float(delta[2])))[0]
            vector = np.degrees(cv2.Rodrigues(spin @ rotation(current))[0].ravel())
            target.rx, target.ry, target.rz = map(float, vector)
        return target

    def _actual_servo_action(self, previous, current):
        if not self._destination_levelling():
            return self._actual_planar_action(previous, current)
        axis = self._levelled_yaw_axis()
        relative = rotation(current) @ rotation(previous).T
        vector = cv2.Rodrigues(relative)[0].ravel()
        yaw = float(vector @ axis)
        expected = cv2.Rodrigues(axis * yaw)[0]
        if np.linalg.norm(relative - expected, ord='fro') > math.radians(PARAMS.PLANAR_RESIDUAL_TOL_DEG):
            raise ServiceError('六点伺服偏离已调平的底座法向')
        return np.array([current.x - previous.x, current.y - previous.y, math.degrees(yaw)])

    def _is_converged(self, error: np.ndarray, policy) -> bool:
        return np.linalg.norm(error[:2]) <= policy.position_px and \
            np.max(np.abs(np.degrees(error[2:]))) <= policy.angle_deg

    def center_place(self, robot, picked):
        del picked  # 放置控制只用图像 UV 特征，不读取或投影 tool/world 几何。
        p, policy = self.piece, self.piece.alignment
        self._restore_source_ring()
        if self.source_ring is None:
            # 兼容从 base_observed 恢复但旧会话尚未保存持件 UV 的情况。
            self.observe_ring(p, "place", robot)
        source_center, source_holes = self._source_features()
        reference_indices = self._reference_hole_indices()
        start = robot.get_tcp_pose()
        if self._destination_levelling():
            taught = self.data.get("auto_level_destination", {}).get("levelled_pose")
            if not taught:
                raise ServiceError("缺少放置观察位调平结果，禁止开始六点伺服")
        else:
            taught = self.data.get("pick_aligned_pose")
        if taught is not None:
            self._actual_servo_action(Pose.from_sequence(taught), start)
        saved_targets = self.data.get("alignment", {}).get("targets")
        previous_holes = None
        if saved_targets is not None:
            candidate = np.asarray(saved_targets, dtype=float)
            if candidate.shape == (p.expected_holes, 2) and np.isfinite(candidate).all():
                previous_holes = candidate

        observation = self._observe_with_association(
            robot, previous_holes, source_center, source_holes
        )
        _, _, _, _, ordered_holes, error = observation
        stable = 0
        jacobian = None

        for iteration in range(policy.max_iterations):
            frame, _, pose, ring, ordered_holes, error = observation
            points = np.vstack((
                source_center,
                source_holes,
                ring.center,
                ordered_holes[reference_indices],
            ))
            if iteration == 0:
                self.save_keyframe(frame, "place_servo_start")
            position_error = float(np.linalg.norm(error[:2]))
            angle_errors_deg = np.degrees(error[2:])
            max_angle_error_deg = float(np.max(np.abs(angle_errors_deg)))
            converged = self._is_converged(error, policy)
            stable_count = stable + 1 if converged else 0
            if converged and stable_count >= policy.stable_frames:
                self.save_keyframe(frame, "place_aligned")
            hole_report = compare_uv_holes(self.source_ring, ring, ordered_holes)
            self.record(
                "uv_six_point_servo",
                feature_error=error.tolist(), reference_hole_indices=reference_indices.tolist(),
                ordered_holes_uv=ordered_holes.tolist(), frame_timestamp=frame.timestamp,
                hole_errors_px=[h["error_px"] for h in hole_report["holes"]],
                hole_rms_px=hole_report["rms_error_px"], hole_max_px=hole_report["max_error_px"],
                iteration=iteration,
                coordinate_frame="image_uv",
                points_uv=points.tolist(),
                error_px=error[:2].tolist(),
                angle_errors_deg=angle_errors_deg.tolist(),
                pose_axis_angle=pose.as_list(),
                center_uv=source_center.tolist(),target_uv=ring.center.tolist(),
                radius_px=ring.radius,fit_residual_px=ring.residual,image=frame.path,
                position_threshold_px=policy.position_px,angle_threshold_deg=policy.angle_deg,
                stable_count=stable_count,stable_frames_required=policy.stable_frames,
            )
            self.context.log(f"[放置对齐] {iteration+1}/{policy.max_iterations} "
                f"圆心误差={position_error:.3f}px 最大孔角误差={max_angle_error_deg:.3f}deg "
                f"稳定帧={stable_count}/{policy.stable_frames} 拟合残差={ring.residual:.3f}px")
            self.preview(
                "align_place", frame, points,
                f"{p.name} UV 多特征对齐 {position_error:.2f}px / "
                f"孔角最大偏差 {max_angle_error_deg:.3f}°",
            )
            self._save_simulation_plot(
                frame, points, error, iteration, policy, pose
            )

            if converged:
                stable += 1
                if stable >= policy.stable_frames:
                    self.data[self.key]["final_points_uv"] = points.tolist()
                    self.data[self.key]["final_error"] = {
                        "position_px": position_error,
                        "angle_errors_deg": angle_errors_deg.tolist(),
                        "max_angle_deg": max_angle_error_deg,
                    }
                    if self.POINTS == 4:
                        self.data[self.key]["final_error"]["angle_deg"] = float(angle_errors_deg[0])
                    self._report_final_holes(frame, ring, ordered_holes, iteration, angle_errors_deg)
                    self.record("uv_six_point_aligned",iteration=iteration,error_px=error[:2].tolist(),
                        position_threshold_px=policy.position_px,angle_threshold_deg=policy.angle_deg,
                        stable_count=stable)
                    return ordered_holes, error, points
                self.context.wait(0 if self.context.is_virtual else policy.settle_s)
                observation = self._observe_with_association(
                    robot, ordered_holes, source_center, source_holes
                )
                continue

            stable = 0
            if jacobian is None:
                jacobian = self._estimate_image_jacobian(
                    robot, start, error, source_center, source_holes, ordered_holes, policy
                )
                observation = self._observe_with_association(
                    robot, self._base_holes_ordered, source_center, source_holes)
                continue  # The probe return can change the observation; never act on stale error.

            delta = self._solve_step(jacobian, error, policy)
            self.record("uv_six_point_control",iteration=iteration,delta_mm_deg=delta.tolist(),
                        feature_error=error.tolist(),
                        jacobian_normalized=jacobian.tolist(),**self._last_control_metrics)
            metrics = self._last_control_metrics
            self.context.log(f"[放置修正] ΔXY=({delta[0]:+.4f}, {delta[1]:+.4f})mm Δyaw={delta[2]:+.4f}deg "
                f"增益={metrics['effective_gain']:.3f} 限幅={'是' if metrics['step_limited'] else '否'}")
            before_pose = robot.get_tcp_pose()
            before_error = error.copy()
            self.guarded_delta(robot, start, delta, policy)
            after_pose = robot.get_tcp_pose()
            after_observation = self._observe_with_association(
                robot, ordered_holes, source_center, source_holes
            )
            after_error = after_observation[-1]
            actual_action = self._actual_servo_action(before_pose, after_pose)
            action_units = np.array([policy.max_step_mm, policy.max_step_mm,
                                     policy.max_step_deg], dtype=float)
            action_normalized = actual_action / action_units
            denominator = float(action_normalized @ action_normalized)
            if denominator > self.tuning.MIN_UPDATE_ACTION_NORM2:
                error_change = self._normalized_feature(
                    self._feature_difference(after_error, before_error), policy
                )
                residual = error_change - jacobian @ action_normalized
                before_jacobian = jacobian.copy()
                jacobian += np.outer(residual, action_normalized) / denominator
                if (not np.isfinite(jacobian).all() or np.linalg.matrix_rank(jacobian) < 3
                        or np.linalg.cond(jacobian) > self.tuning.JACOBIAN_CONDITION_MAX):
                    raise ServiceError("在线更新后 UV 雅可比退化，停止运动")
                self.record("uv_six_point_jacobian_update", persist=False, iteration=iteration,
                            actual_delta_mm_deg=actual_action.tolist(), pose=after_pose.as_list(),
                            feature_delta_normalized=error_change.tolist(),
                            update_status="accepted", jacobian_before=before_jacobian.tolist(),
                            prediction_residual_vector=residual.tolist(),
                            prediction_residual=float(np.linalg.norm(residual)),
                            jacobian_normalized=jacobian.tolist(), jacobian_condition=float(np.linalg.cond(jacobian)))
            else:
                self.record("uv_six_point_jacobian_update", persist=False, iteration=iteration,
                            actual_delta_mm_deg=actual_action.tolist(), pose=after_pose.as_list(),
                            update_status="small_motion")
            observation = after_observation

        raise ServiceError("UV 多特征视觉伺服未收敛，禁止下降和释放工件")

    def verify_place(self, robot):
        """下降前重新确认同一对 UV 圆心/径向孔点仍在像素容差内。"""
        self._restore_source_ring()
        if self.source_ring is None:
            self.observe_ring(self.piece, "place", robot)
        source_center, source_holes = self._source_features()
        reference_indices = self._reference_hole_indices()
        previous = np.asarray(self.data.get("alignment", {}).get("targets", []), dtype=float)
        if previous.shape != (self.piece.expected_holes, 2) or not np.isfinite(previous).all():
            previous = self._base_holes_ordered

        stable = 0
        errors_px = []
        angles_deg = []
        policy = self.piece.alignment
        for iteration in range(policy.stable_frames):
            observation = self._observe_with_association(
                robot, previous, source_center, source_holes
            )
            frame, _, pose, ring, ordered, error = observation
            points = np.vstack((
                source_center,
                source_holes,
                ring.center,
                ordered[reference_indices],
            ))
            angle_errors_deg = np.degrees(error[2:])
            max_angle_error_deg = float(np.max(np.abs(angle_errors_deg)))
            passed = self._is_converged(error, policy)
            errors_px.append(float(np.linalg.norm(error[:2])))
            angles_deg.append(max_angle_error_deg)
            stable_count = stable + 1 if passed else 0
            if not passed or iteration == policy.stable_frames - 1:
                self.save_keyframe(frame, "place_verify_passed" if passed else "place_verify_failed")
            self.record("uv_six_point_verify", persist=False, iteration=iteration,
                        feature_error=error.tolist(), frame_timestamp=frame.timestamp,
                        error_px=error[:2].tolist(), angle_errors_deg=angle_errors_deg.tolist(),
                        center_uv=source_center.tolist(), target_uv=ring.center.tolist(),
                        points_uv=points.tolist(), pose_axis_angle=pose.as_list(),
                        radius_px=ring.radius, fit_residual_px=ring.residual, image=frame.path,
                        position_threshold_px=policy.position_px, angle_threshold_deg=policy.angle_deg,
                        stable_count=stable_count, stable_frames_required=policy.stable_frames,
                        verification_passed=passed)
            self.context.log(f"[放置复核] {iteration+1}/{policy.stable_frames} "
                f"圆心误差={np.linalg.norm(error[:2]):.3f}px 最大孔角误差={max_angle_error_deg:.3f}deg "
                f"结果={'通过' if passed else '超限'}")
            self.preview(
                "verify_place", frame, points,
                f"下降前 UV 复核 {np.linalg.norm(error[:2]):.2f}px / "
                f"孔角最大偏差 {max_angle_error_deg:.3f}°",
            )
            stable = stable_count
            previous = ordered
            self.context.wait(0 if self.context.is_virtual else policy.settle_s)
        # 静止重拍受检测噪声影响，用中位数并留余量；持续偏离才禁止放置。
        if stable != policy.stable_frames and (
                float(np.median(errors_px)) > policy.position_px * 1.25
                or float(np.median(angles_deg)) > policy.angle_deg * 1.5):
            raise ServiceError("下降前多特征 UV 误差超限，禁止放置")


def _reference_from_session_or_arg(session: UVRingServoSession, explicit: Path | None) -> Path:
    return session.load_uv_reference(explicit)


def phase2_main(controller, argv=None, *, configuration_paths=None,
                default_piece=None) -> int:
    configuration_paths = configuration_paths or default_paths
    default_piece = default_piece or COMMON.PIECE_NAME
    parser = argparse.ArgumentParser(description="第二阶段：UV 图像多特征视觉伺服对齐并放置")
    parser.add_argument("--mode", choices=("real", "virtual"), default=COMMON.DEFAULT_MODE)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--settings", type=Path, default=None)
    parser.add_argument("--session", type=Path, default=None)
    parser.add_argument("--piece", default=default_piece)
    parser.add_argument("--reference", type=Path,
                        help="第一阶段 phase1_pick_uv.py 生成的 UV JSON；默认从同一会话事件读取")
    parser.add_argument("--check", action="store_true", help="仅检查配置和 UV 参考，不连接设备")
    from loader_app.auto_level.config import add_arguments, resolve_auto_level_options
    add_arguments(parser)
    add_position_preset_arguments(parser)
    add_telemetry_arguments(parser)
    parser.add_argument(
        "--save-plot", action=argparse.BooleanOptionalAction, default=controller.TUNING.SAVE_PLOT,
        help="保存多特征仿真 PNG，不创建窗口；--no-save-plot 关闭",
    )
    args = parser.parse_args(argv)

    if args.position_preset is None:
        generated_profile, generated_settings = configuration_paths(args.mode, controller.POINTS)
    else:
        generated_profile, generated_settings = configuration_paths(
            args.mode, controller.POINTS, position_preset=args.position_preset,
        )
    profile = args.profile or generated_profile
    args.settings = args.settings or generated_settings
    args.session = args.session or workspace() / COMMON.DEFAULT_SESSION_FILENAME
    session = None
    run = None
    outcome, message = "failed", ""
    previous_handler = None
    try:
        session = controller(
            profile,
            args.settings,
            args.session,
            mode=args.mode,
            piece_name=args.piece,
            reference_path=args.reference,
            save_plot=args.save_plot,
            auto_level=resolve_auto_level_options(args),
            log_callback=lambda level, message: print(f"[{level}] {message}"),
        )
        if not args.check:
            run = start_telemetry(session,args)
        if session.data["phase"] == "complete" and not args.check:
            print("[OK] 第二阶段已完成；不会重复执行放置动作")
            outcome = "reported_success"
            return 0
        phase = session.data["phase"]
        already_released = phase in {"released", "released_lifted", "complete"}
        if not already_released and session.data.get("holding") is not True:
            raise ServiceError("第二阶段要求会话确认工件仍处于磁吸持有状态")
        reference = _reference_from_session_or_arg(session, args.reference)
        if args.check:
            for step, *_ in STEPS[6:]:
                session.validate_step(step)
            print(f"[OK] 第二阶段 UV 配置检查通过：{reference}")
            print("[OK] 控制目标为多特征 image_uv 特征；检查未连接设备")
            return 0

        if session.data.get("blocked"):
            raise ServiceError("会话处于中断待核查状态；请先检查现场并使用 --recover 恢复")
        if session.data["phase"] not in {
            "holding_lifted", "above_base", "base_observed", "place_aligned",
            "place_contact", "released", "released_lifted", "complete",
        }:
            raise ServiceError(
                f"第二阶段需要 holding_lifted 到 place_aligned 的会话阶段，当前为 {session.data['phase']}"
            )
        for step, *_ in STEPS[6:]:
            session.validate_step(step)
        previous_handler = signal.signal(
            signal.SIGINT,
            lambda *_: session.context.request_cancel(),
        )
        result = session.run_module("place")
        print(f"[OK] 第二阶段完成；当前会话阶段：{result}")
        if session.reporter is not None and session.reporter.image_saved:
            print(f"[INFO] 多特征仿真图已保存：{session.reporter.output_path}")
        outcome = "reported_success"
        return 0
    except Exception as exc:
        message = record_error(run,exc)
        print(f"[错误] 第二阶段中止：{exc}")
        return 1
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGINT, previous_handler)
        try:
            if session is not None:
                session.close()
        finally:
            finish_telemetry(run,outcome,message)
