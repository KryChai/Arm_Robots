"""Bridge the Provider observation algorithms to the assembly camera and robot."""
from pathlib import Path
from dataclasses import asdict
import time
from uuid import uuid4

import cv2
import numpy as np
from experiment_recording import current_recording, unique_image_name

from .ellipse import EllipseArrayClient
from .detection import DetectionArrayClient
from .focus import CameraError, ServiceError, _cached_record, _same_pose, _write_focus, scan_focus
from .geometry import MeasurementError, PoseFeatures, finite
from .level import Observation, RotationServo
from .rotations import angular_distance
from .xy import RLSXY, XYObservation


def _write_png(path, frame):
    encoded, data = cv2.imencode(".png", frame)
    if not encoded:
        raise CameraError("无法编码对焦原图")
    path.write_bytes(data.tobytes())


class LockedHoleClient:
    """Measure the low-view single hole while retaining the high-view task ID."""

    count = 1

    def __init__(self, tracker, directory, default_radius):
        self.tracker, self.directory, self.default_radius = tracker, directory, default_radius
        if tracker is None or tracker.target_id is None:
            raise ValueError("低位单孔搜焦前必须锁定高位目标")
        self.target_id = tracker.target_id

    def detect(self, frame):
        context = current_recording()
        if context is None:
            path = self.directory / f"focus_{self.tracker.frame_number + 1}.png"
            _write_png(path, frame)
        else:
            path = context.store_frame(frame, self.directory / unique_image_name("focus_low", ".png"),
                                       role="focus_low")
        hole = self.tracker.measure(path)
        if hole is None or self.tracker.target_id != self.target_id:
            raise MeasurementError("低位原图未确认原锁定目标")
        bbox = self.tracker.last_measurement_bbox
        radius = self.default_radius if bbox is None else max(bbox[2]-bbox[0], bbox[3]-bbox[1])/2
        return np.array([hole[:2]]), np.array([radius])


class ObservationLearning:
    def __init__(self, config, camera, detection_url, record, *, autofocus=None):
        self.config, self.camera, self.record = config, camera, record
        self.autofocus = autofocus
        if camera.camera_index != config.camera_index:
            raise ValueError("相机采集索引与观察标定不一致")
        self.ellipse = (EllipseArrayClient(detection_url, config.camera, config.ring_hole_count)
                        if config.level_mode != "off" else None)
        self.focus_client = (DetectionArrayClient(detection_url, config.camera.image_size)
                             if config.focus_enabled else None)
        self.tool_offset = config.tcp_offset
        self.focus = None
        self.level_frame = 0
        self.xy_cache = {}
        from circle_visualization import clean
        self.record("observation_config", config=clean(asdict(config)))

    def check_tool(self, robot):
        offset = finite(robot.get_tcp_offset(), (6,))
        cfg = self.config
        if self.tool_offset is None:
            self.tool_offset = offset.copy()
            self.record("tool_reference", tcp_offset=offset.tolist())
        if not _same_pose(self.tool_offset, offset, cfg.control.position_mm, cfg.control.arrival_deg):
            raise RuntimeError("当前工具 TCP 偏移与观察标定不同")

    def _check_pose(self, robot, anchor):
        actual = robot.get_current_tcp_pose()
        cfg = self.config.control
        if not _same_pose(actual, anchor, cfg.position_mm, cfg.arrival_deg):
            raise RuntimeError("拍照过程中实际 TCP 移动或与观察标定位置不同")
        self.check_tool(robot)
        return actual

    def _hold_focus(self, focus):
        self.camera.set_manual_focus(focus)
        time.sleep(self.config.focus_settings.settle_s)
        self.focus = focus
        self.record("focus_locked", focus=focus)

    def _release_focus(self):
        if self.focus is not None:
            self.camera.release_manual_focus()
            self.focus = None

    def _current_focus(self):
        self._release_focus()
        if self.autofocus is not None:
            self.autofocus()
        return self.camera.get_current_focus()

    def _learn_focus(self, robot, workpoint, client, anchor):
        cfg = self.config
        before = robot.get_current_tcp_pose()
        self.check_tool(robot)
        focus_key = cfg.focus_fingerprint or cfg.fingerprint
        path = cfg.cache_dir / focus_key / f"{workpoint}.json"
        cached = _cached_record(path, before, cfg.control)
        started = time.perf_counter()
        try:
            result, frame = scan_focus(cfg, self.camera, client, cached, before, workpoint=workpoint, anchor=anchor)
            self._check_pose(robot, before)
            path.parent.mkdir(parents=True, exist_ok=True)
            evidence = path.with_name(f"{workpoint}_{uuid4().hex}.png")
            context = current_recording()
            if context is None:
                _write_png(evidence, frame)
                image = str(evidence.resolve())
            else:
                evidence = context.store_frame(frame, evidence, role=f"focus_{workpoint}_final")
                image = context.reference(evidence)
            # Cache paths remain valid after the current task exits.
            result.update(version=2, workpoint=workpoint, pose=before,
                          image=str(Path(evidence).resolve()) if image is not None else None,
                          fingerprint=focus_key, camera_id=cfg.camera_id,
                          duration_s=time.perf_counter() - started)
            audit = {**result, "image": image, "capture_id": Path(evidence).stem}
            if not result["geometry_verified"]:
                candidate = path.with_suffix(".candidate.json")
                _write_focus(candidate, result)
                self.record("focus_reference_required", focus_file=str(candidate), **audit)
                raise ServiceError(f"已找到清晰档位 {result['focus']}，缺少可信孔心参考。"
                                   f"已保存候选记录 {candidate.resolve()}，请复核后更新标定")
            _write_focus(path, result)
            self.focus = result["focus"]
            self.record("focus_learned", focus_file=str(path), **audit)
            print(f"[观察学习] {workpoint} 焦距档位={self.focus}，孔心参考={result['reference_source']}")
        except Exception as error:
            self.record("focus_failed", workpoint=workpoint, reason=str(error),
                        duration_s=time.perf_counter() - started)
            try:
                self._hold_focus(anchor)
            except CameraError as restore_error:
                print(f"[观察学习] 恢复标定档位失败：{restore_error}")
            raise
        finally:
            self.camera.update_focus_preview()

    def prepare_high(self, robot, move):
        cfg = self.config
        anchor_pose = robot.get_current_tcp_pose() if cfg.expected_high_tcp is None else cfg.expected_high_tcp
        self._check_pose(robot, anchor_pose)
        if cfg.focus_enabled:
            self.focus_client.begin_search()
            anchor = self._current_focus() if cfg.calibration_focus is None else cfg.calibration_focus
            self._learn_focus(robot, "high", self.focus_client, anchor)
        elif cfg.level_mode != "off" or (cfg.xy_settings.mode != "fixed" and cfg.high_xy):
            focus = cfg.level_focus if cfg.level_mode != "off" else cfg.high_xy.focus
            if focus is None:
                focus = self._current_focus()
            self._hold_focus(focus)
        else:
            self._release_focus()
        if cfg.level_mode != "off":
            self._level(robot, move)
        return self.focus is not None

    def prepare_low(self, robot, tracker, directory):
        cfg = self.config
        self.check_tool(robot)
        if cfg.focus_enabled:
            client = LockedHoleClient(tracker, Path(directory), cfg.low_hole_roi_radius_px)
            anchor = self._current_focus() if cfg.low_calibration_focus is None else cfg.low_calibration_focus
            self._learn_focus(robot, "low", client, anchor)
        elif cfg.xy_settings.mode != "fixed" and cfg.low_xy is not None:
            focus = self._current_focus() if cfg.low_xy.focus is None else cfg.low_xy.focus
            self._hold_focus(focus)
        else:
            self._release_focus()
        return self.focus is not None

    def _level(self, robot, move):
        cfg = self.config
        if cfg.level_focus is not None and self.focus != cfg.level_focus:
            raise RuntimeError("调平的当前焦距与相机几何标定焦距不同")
        if cfg.level_mode == "active" and not cfg.observation_only:
            raise RuntimeError("主动调平仅在高位观察诊断中执行")
        features = PoseFeatures(cfg.camera, cfg.ring_hole_count, cfg.ring_radius_mm, method=cfg.pose_method)

        def measure():
            before = robot.get_current_tcp_pose()
            readings, metadata = [], []
            for _ in range(3):
                frame = self.camera.fresh_frame()
                timestamp = time.perf_counter()
                points, _ = self.ellipse.detect(frame)
                feature, details = features(points)
                readings.append(feature)
                metadata.append(details)
            actual = self._check_pose(robot, before)
            self.level_frame += 1
            return Observation(np.median(readings, axis=0), actual, self.level_frame, timestamp,
                               np.std(readings, axis=0), metadata)

        def record(event, **values):
            self.record(f"level_{event}", **values)

        if cfg.level_mode == "measure":
            sample = measure()
            record("measured", tilt_deg=float(np.rad2deg(np.linalg.norm(sample.feature))),
                   feature=sample.feature.tolist(), noise=sample.noise.tolist(), samples=sample.metadata)
            print(f"[观察学习] 高位测量倾角 {np.rad2deg(np.linalg.norm(sample.feature)):.3f}°")
            return

        def checked_move(target):
            self.check_tool(robot)
            move(target)
            time.sleep(cfg.focus_settings.settle_s)

        servo = RotationServo(measure, robot.get_current_tcp_pose, checked_move,
                              np.deg2rad([cfg.level_tolerance_deg] * 2), cfg.control,
                              record=record, camera_rotation=cfg.camera_rotation_in_tcp)
        servo.run()

    def start_xy(self, workpoint, robot, tracker, baseline, move, measure):
        cfg = self.config
        stage = cfg.high_xy if workpoint == "high" else cfg.low_xy
        if cfg.xy_settings.mode == "fixed" or stage is None:
            return None
        if tracker is None or tracker.target_id is None or self.focus is None:
            raise RuntimeError("XY 学习需要已经锁定的原孔和已确认的手动对焦")
        if stage.jacobian is not None and stage.focus is not None and self.focus != stage.focus:
            if cfg.xy_settings.mode == "shadow":
                self.record("xy_skipped", workpoint=workpoint, reason="focus_changed")
                return None
            raise RuntimeError(f"{workpoint} 对焦档位与实测 XY 矩阵不一致，请重新标定或使用微探针")
        self.check_tool(robot)
        reference_pose = np.asarray(robot.get_current_tcp_pose())
        key = (workpoint, self.focus)
        cache = self.xy_cache.get(key)
        initialization = "cache"
        if (cache is not None and abs(reference_pose[2]-cache[0][2]) <= cfg.control.position_mm
                and angular_distance(reference_pose, cache[0]) <= cfg.control.arrival_deg
                and np.linalg.norm(reference_pose[:2] - cache[0][:2]) <= cfg.xy_settings.max_pair_motion_mm):
            learner = cache[1]
        else:
            matrix = baseline if stage.jacobian is None else stage.jacobian
            initialization = "baseline" if stage.jacobian is None else "configured"
            if stage.probe_mm is not None:
                matrix = self._probe_xy(robot, tracker, stage, move, measure)
                initialization = "probe"
            learner = RLSXY(matrix, cfg.xy_settings, position_mm=cfg.control.position_mm,
                            angle_deg=cfg.control.arrival_deg)
            self.xy_cache[key] = (reference_pose, learner)
        self.record("xy_stage_start", workpoint=workpoint, focus=self.focus, target_id=tracker.target_id,
                    initialization=initialization, jacobian=learner.J.tolist(), reference_tcp=reference_pose.tolist())
        return XYStage(self, workpoint, stage, learner, robot, tracker, baseline, reference_pose)

    def _probe_xy(self, robot, tracker, stage, move, measure):
        cfg = self.config
        origin = np.asarray(robot.get_current_tcp_pose())
        target_id = tracker.target_id
        center = np.asarray(measure(None)[:2])
        backend_id = tracker.last_measurement_backend_id
        motion, pixels = [], []
        for axis in range(2):
            for sign in (1, -1):
                target = origin.copy()
                target[axis] += sign*stage.probe_mm
                self.check_tool(robot)
                move(target.tolist())
                actual = np.asarray(robot.get_current_tcp_pose())
                if (abs(actual[2]-origin[2]) > cfg.control.position_mm
                        or angular_distance(actual, origin) > cfg.control.arrival_deg
                        or np.linalg.norm(actual[:2]-target[:2]) > stage.probe_mm/2):
                    raise RuntimeError("XY 微探针未在同一高度和姿态到位")
                delta = actual[:2]-origin[:2]
                moved = np.asarray(measure(None)[:2])
                if tracker.target_id != target_id or tracker.last_measurement_backend_id != backend_id:
                    raise RuntimeError("XY 微探针丢失原锁定孔")
                motion.append(delta)
                pixels.append(moved-center)
                self.check_tool(robot)
                move(origin.tolist())
                returned = np.asarray(measure(None)[:2])
                self._check_pose(robot, origin)
                if (tracker.target_id != target_id or tracker.last_measurement_backend_id != backend_id
                        or np.linalg.norm(returned-center) > max(2., 4*stage.noise_px)):
                    raise RuntimeError("XY 微探针返回后孔心不一致")
        motion, pixels = np.asarray(motion), np.asarray(pixels)
        if np.linalg.svd(motion, compute_uv=False)[-1] < .5*stage.probe_mm:
            raise RuntimeError("XY 微探针的实际位移不足以辨识两轴")
        matrix = np.linalg.lstsq(motion, pixels, rcond=None)[0].T
        residual = np.max(np.linalg.norm(pixels - motion @ matrix.T, axis=1))
        if (np.linalg.svd(motion @ matrix.T, compute_uv=False)[-1] < max(2., 3*stage.noise_px)
                or residual > max(2., 4*stage.noise_px)):
            raise RuntimeError("XY 微探针视觉位移低于噪声，或残差超限")
        self.record("xy_calibrated", jacobian=matrix.tolist(), residual_px=float(residual))
        return matrix


class XYStage:
    def __init__(self, runtime, workpoint, stage, learner, robot, tracker, baseline, reference):
        self.runtime, self.workpoint, self.stage, self.learner = runtime, workpoint, stage, learner
        self.robot, self.tracker, self.baseline, self.reference = robot, tracker, baseline, reference
        self.focus, self.target = runtime.focus, tracker.target_id
        self.previous = None

    @property
    def matrix(self):
        return self.learner.J if self.learner.cfg.mode == "online" else self.baseline

    def break_pair(self):
        self.previous = None

    def observe(self, hole, timestamp, capture_pose):
        cfg = self.runtime.config
        if self.runtime.focus != self.focus or self.tracker.target_id != self.target:
            raise RuntimeError("XY 观测的焦距或目标已改变")
        pose = self.runtime._check_pose(self.robot, capture_pose)
        if (abs(pose[2]-self.reference[2]) > cfg.control.position_mm
                or angular_distance(pose, self.reference) > cfg.control.arrival_deg):
            raise RuntimeError("XY 观测高度或姿态发生变化")
        sample = XYObservation(hole[:2], pose, self.tracker.frame_number, timestamp, self.stage.noise_px,
                               f"{self.workpoint}:{self.target}:{self.focus}:{self.tracker.last_measurement_backend_id}",
                               pair_eligible=self.tracker.last_measurement_direct)
        if self.previous is not None:
            audit = self.learner.update(self.previous, sample, now=time.monotonic())
            self.runtime.record("xy_learning", workpoint=self.workpoint, **audit)
        self.previous = sample
