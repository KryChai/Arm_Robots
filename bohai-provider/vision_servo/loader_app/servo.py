from __future__ import annotations
import cv2
import numpy as np
import threading
import time
from pathlib import Path
from loader_app.core.types import Pose
from loader_app.core.exceptions import ServiceError
from loader_app.profile import vec, waypoint_pose
from loader_app.reporting import draw_servo_references
from parameters import common as COMMON
from loader_app.geometry import planar_delta, rotation_distance_deg
from loader_app.pick_uv import fit_pixel_ring, image_center, pick_control_step, validate_pick_uv


class _AsyncImageWriter:
    """后台线程写标注图：每个路径只保留最新一帧，避免 4K 编码阻塞伺服循环。"""

    def __init__(self):
        self._condition = threading.Condition()
        self._pending: dict[str, tuple[np.ndarray, str]] = {}
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="annotation-writer", daemon=True)
        self._thread.start()

    def submit(self, path, image, ext=".png"):
        with self._condition:
            if self._closed:
                return
            self._pending[str(path)] = (image, ext)
            self._condition.notify()

    def _run(self):
        while True:
            with self._condition:
                while not self._pending and not self._closed:
                    self._condition.wait()
                if self._closed and not self._pending:
                    return
                path, (image, ext) = self._pending.popitem()
            try:
                ok, buffer = cv2.imencode(ext, image)
                if not ok:
                    continue
                target = Path(path)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name + ".tmp")
                temporary.write_bytes(buffer.tobytes())
                temporary.replace(target)
            except Exception:  # noqa: BLE001 - 标注图失败不影响伺服
                continue

    def close(self, timeout=5.0):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._thread.join(timeout)


class ServoHelpers:
    def _image_writer(self):
        if getattr(self, "_async_writer", None) is None:
            self._async_writer = _AsyncImageWriter()
        return self._async_writer

    def path(self, robot, path):
        for waypoint in path:
            self.context.raise_if_cancelled()
            started=time.monotonic()
            coordinates = waypoint_pose(waypoint)
            if len(coordinates) == 3:
                current = vec(robot.get_tcp_pose().as_list(), 6, "当前 TCP 位姿")
                coordinates = [*coordinates, *current[3:]]
            target = Pose.from_sequence(coordinates)
            if self.level_config is not None and self.data.get("active_step") == "transfer":
                # Preserve the learned tilt, applying only the taught in-plane yaw change.
                from loader_app.geometry import rotation, planar_orientation_compatible
                taught = waypoint_pose(self.piece.pick_path[-1])
                if len(taught) == 3:
                    taught = self.data["auto_level_result"]["observation_pose"]
                original = Pose.from_sequence(taught)
                if not planar_orientation_compatible(original, target):
                    raise ServiceError("搬运示教包含非平面旋转；需重新验证取放姿态")
                relative = rotation(target) @ rotation(original).T
                levelled = Pose.from_sequence(self.data["pick_aligned_pose"])
                vector = np.degrees(cv2.Rodrigues(relative @ rotation(levelled))[0].ravel())
                target.rx, target.ry, target.rz = map(float, vector)
            self.record("motion_started",persist=False,target_pose=target.as_list(),target_joints=waypoint.joints,
                        motion_kind="taught_path",update_pose=False)
            if waypoint.joints:
                robot.move_joints(waypoint.joints, speed=waypoint.speed, acc=waypoint.acc,
                                  block=True, virtual_pose=waypoint.virtual_pose)
            else:
                robot.move_tcp_joint(target, speed=waypoint.speed, acc=waypoint.acc, block=True)
            self.record("motion_completed",persist=False,target_pose=target.as_list(),actual_pose=robot.get_tcp_pose().as_list(),
                        duration_s=time.monotonic()-started,motion_kind="taught_path",update_pose=False)
        self.check_pose(robot.get_tcp_pose(), target)
        self.context.wait(0 if self.context.is_virtual else COMMON.PATH_SETTLE_S)

    @staticmethod
    def check_pose(actual, expected, xyz_tolerance=COMMON.POSE_XYZ_TOL_MM, angle_tolerance=COMMON.POSE_ANGLE_TOL_DEG):
        if not np.isfinite(actual.as_list()).all() or not np.isfinite(expected.as_list()).all():
            raise ServiceError("机器人实际或预定位姿含无效数值")
        xyz = np.linalg.norm(np.array(actual.as_list()[:3])-expected.as_list()[:3])
        if xyz > xyz_tolerance or rotation_distance_deg(actual, expected) > angle_tolerance:
            raise ServiceError("机器人未到达预定示教/退出位姿")

    def observe_ring(self, piece, stage, robot, *, capture_tag=None):
        policy = piece.pickup if stage == "pick" else piece.alignment
        tag = capture_tag or self.data.get("active_step") or f"detect_{stage}"
        frame = None

        def save_capture(captured):
            nonlocal frame
            frame = captured
            self.save_image(frame, tag)

        error = None
        for attempt in range(policy.detection_retries+1):
            self.context.raise_if_cancelled()
            started=time.monotonic()
            frame=result=None
            try:
                frame, result, pose = self.vision.observe(piece, stage, robot, on_capture=save_capture)
                observed=time.monotonic()
                pixels = [d.center for d in result.detections]
                ring = fit_pixel_ring(pixels, piece.expected_holes, frame.width, frame.height,
                                      piece.pick_uv, piece.min_required_holes)
                self._last_observation_metrics=dict(attempt=attempt+1,duration_s=time.monotonic()-started,
                    acquisition_detection_s=observed-started,fit_s=time.monotonic()-observed)
                return frame, result, pose, ring
            except ServiceError as exc:
                error = exc
                if frame is not None and attempt == policy.detection_retries:
                    self.save_keyframe(frame, f"{stage}_detection_failed")
                image=frame.path if frame is not None else None
                self.record("detection_failed",update_pose=False,observation_stage=stage,
                    attempt=attempt+1,duration_s=time.monotonic()-started,error=str(exc),image=image,
                    backend_response=getattr(result,"raw",{}) if result is not None else None,
                    holes_uv=[d.center for d in result.detections] if result is not None else None)
                self.context.log(f"[识别] {stage} 第 {attempt+1}/{policy.detection_retries+1} 次失败：{exc}",level="WARNING")
                self.context.wait(0 if self.context.is_virtual else policy.settle_s)
        raise ServiceError(f"圆环观测重试失败: {error}")

    def preview(self, node_id, frame, points, title):
        if not frame.path:
            self.context.raise_if_cancelled()
            return
        image = frame.image.copy()
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        height, width = image.shape[:2]
        radius = max(7, round(width / 480))
        font = max(0.5, round(width / 2400, 2))
        for index, point in enumerate(points):
            if np.isfinite(point).all():
                xy = tuple(round(float(v)) for v in point)
                cv2.circle(image, xy, radius, (0, 255, 255), 2)
                label = f"P{index+1}"
                anchor = (xy[0] + radius + 2, max(radius + 2, xy[1] - radius - 2))
                cv2.putText(image, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, font, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(image, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, font, (0, 255, 255), 2, cv2.LINE_AA)
        from parameters.common import SAVE_DEBUG_IMAGES
        if SAVE_DEBUG_IMAGES:
            self._image_writer().submit(self.report_dir / f"{node_id}-annotated.png", image)
        self.context.raise_if_cancelled()

    def preview_rings(self, node_id, frame, target_center, target_holes, reference, *, servo_points=None):
        """保存"检测目标 + 已保存盖板参考"的双环标注图。

        目标孔用绿色 H01.. 编号，目标圆心用橙色十字；盖板参考沿用第一阶段
        编号：P1 圆心、P2.. 各孔位，黄色绘制。有已配对的伺服点时用紫色标出并连线。
        """
        image = frame.image.copy()
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        height, width = image.shape[:2]
        radius = max(7, round(width / 480))
        cross = max(10, round(14 * width / 3840))
        marker = max(16, round(20 * width / 3840))
        font = max(0.5, round(width / 2400, 2))
        reference_color, target_color, center_color = (0, 255, 255), (60, 235, 60), (0, 165, 255)

        def label(text, point, color, below=False):
            offset = radius + 2
            y = int(round(float(point[1]))) + (offset + round(font * 18) if below else -offset)
            anchor = (int(round(float(point[0]))) + offset, max(radius + 4, y))
            cv2.putText(image, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, font, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(image, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, font, color, 2, cv2.LINE_AA)

        if servo_points is not None:
            draw_servo_references(image, servo_points, radius, font)

        if reference is not None:
            reference_center = np.asarray(reference.center, dtype=float)
            reference_holes = np.asarray(reference.holes, dtype=float)
            cv2.drawMarker(image, tuple(int(round(v)) for v in reference_center), reference_color,
                           cv2.MARKER_TILTED_CROSS, marker, 2, cv2.LINE_AA)
            label("P1", reference_center, reference_color, below=True)
            for index, hole in enumerate(reference_holes, 1):
                cv2.circle(image, tuple(int(round(float(v))) for v in hole), radius,
                           reference_color, 2, cv2.LINE_AA)
                label(f"P{index+1}", hole, reference_color, below=True)

        center = np.asarray(target_center, dtype=float)
        target_array = np.asarray(target_holes, dtype=float)
        cv2.drawMarker(image, tuple(int(round(v)) for v in center), center_color,
                       cv2.MARKER_TILTED_CROSS, marker, 2, cv2.LINE_AA)
        label("C", center, center_color, below=True)
        image_center_xy = (width // 2, height // 2)
        cv2.drawMarker(image, image_center_xy, (255, 255, 255), cv2.MARKER_CROSS,
                       max(12, round(18 * width / 3840)), 1, cv2.LINE_AA)
        for index, hole in enumerate(target_array, 1):
            xy = tuple(int(round(float(v))) for v in hole)
            cv2.circle(image, xy, radius, target_color, 2, cv2.LINE_AA)
            cv2.drawMarker(image, xy, target_color, cv2.MARKER_CROSS, cross, 1, cv2.LINE_AA)
            label(f"H{index:02d}", hole, target_color)

        if getattr(self, "show_live_view", False):
            self._show_live(image)

        from parameters.common import SAVE_DEBUG_IMAGES
        if SAVE_DEBUG_IMAGES:
            self._image_writer().submit(self.report_dir / f"{node_id}-annotated.png", image)
        # 对齐实时画面同步存入本次运行的 captures，便于运行结束后直接查看。
        run_path = self.capture_dir / f"{node_id}-annotated.png"
        if run_path != self.report_dir / f"{node_id}-annotated.png":
            self._image_writer().submit(run_path, image)
        self.context.raise_if_cancelled()

    def _show_live(self, image, *, window="Stage 2 live view"):
        """把当前标注帧写入固定文件，由独立查看进程实时显示（控制器本身不建窗口）。"""
        try:
            import subprocess
            import sys
            process = getattr(self, "_live_proc", None)
            if process is not None and process.poll() is not None:
                return False
            self.report_dir.mkdir(parents=True, exist_ok=True)
            live_path = self.report_dir / "live_view.jpg"
            height, width = image.shape[:2]
            target_w = 1600
            preview = image if width <= target_w else cv2.resize(
                image, (target_w, round(height * target_w / width)), interpolation=cv2.INTER_AREA)
            ok, buffer = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok:
                raise ServiceError("实时画面编码失败")
            temporary = live_path.with_name(live_path.name + ".tmp")
            temporary.write_bytes(buffer.tobytes())
            temporary.replace(live_path)
            if getattr(self, "_live_proc", None) is None:
                viewer = Path(__file__).resolve().parents[1] / "tools" / "live_view.py"
                self._live_proc = subprocess.Popen(
                    [sys.executable, str(viewer), "--path", str(live_path), "--window", window])
            return True
        except Exception as exc:  # noqa: BLE001 - 无法启动查看进程时退回只保存图片
            self.show_live_view = False
            self._live_proc = None
            self.context.log(f"实时画面显示不可用，已关闭：{exc}", level="WARNING")
            return False

    def servo_target(self, current, delta):
        return planar_delta(current, delta)

    def guarded_delta(self, robot, start, delta, policy, *, fixed_pose=None):
        current = robot.get_tcp_pose()
        target = self.servo_target(current, delta)
        if fixed_pose is not None:
            target.z, target.rx, target.ry, target.rz = fixed_pose.z, fixed_pose.rx, fixed_pose.ry, fixed_pose.rz
        if np.linalg.norm(np.array(target.as_list()[:2])-start.as_list()[:2]) > policy.max_travel_mm:
            raise ServiceError("伺服累计平移超过配置范围")
        if rotation_distance_deg(target, start) > policy.max_rotation_deg:
            raise ServiceError("伺服累计旋转超过配置范围")
        self.context.raise_if_cancelled()
        started=time.monotonic()
        self.record("motion_started",persist=False,target_pose=target.as_list(),pose=current.as_list(),
                    motion_kind="servo_xy" if fixed_pose is not None else "servo_xy_yaw",update_pose=False)
        robot.move_tcp_joint(target, speed=COMMON.SERVO_SPEED, acc=COMMON.SERVO_ACC, block=True)
        actual=robot.get_tcp_pose()
        self.check_pose(actual, target)
        self.record("motion_completed",persist=False,target_pose=target.as_list(),actual_pose=actual.as_list(),
                    duration_s=time.monotonic()-started,motion_kind="servo_xy" if fixed_pose is not None else "servo_xy_yaw",update_pose=False)
        self.context.wait(0 if self.context.is_virtual else policy.settle_s)
        return target

    def center_pick(self, robot):
        p = self.piece
        validate_pick_uv(p.pick_uv)
        from loader_app.auto_level.runtime import learned_xy
        jacobian = learned_xy(self, robot).copy()
        if self.level_config is not None and 'xy_learning' in self.level_config.data:
            from loader_app.auto_level.pick_xy import PickXYLearning
            with PickXYLearning(self,robot,jacobian) as learning:
                return self._center_pick_xy(robot,jacobian,learning)
        return self._center_pick_xy(robot,jacobian)

    def _center_pick_xy(self,robot,jacobian,learning=None):
        p = self.piece
        node_id = 'align_pick'
        start = robot.get_tcp_pose()
        stable = []
        last_ring = None
        for iteration in range(p.pickup.max_iterations):
            if learning is None:
                frame, result, pose, ring = self.observe_ring(p, "pick", robot)
            else:
                (frame,result,pose,ring),jacobian=learning.observe(iteration)
            self.check_pose(pose, Pose(pose.x, pose.y, start.z, start.rx, start.ry, start.rz))
            from loader_app.pick_uv import pick_target_uv
            target_pixel = pick_target_uv(frame.width, frame.height, self.data)
            center_pixel = ring.center
            error = center_pixel-target_pixel
            candidates=(stable+[center_pixel])[-p.pickup.stable_frames:] if np.linalg.norm(error)<=p.pickup.position_px else []
            spread=float(np.max(np.linalg.norm(candidates-np.mean(candidates,axis=0),axis=1))) if candidates else None
            self.record("pick_servo", iteration=iteration, center_uv=center_pixel.tolist(),
                        target_uv=target_pixel.tolist(), error_px=error.tolist(),
                        jacobian_px_per_mm=jacobian.tolist(), pose=pose.as_list(),
                        radius_px=ring.radius,fit_residual_px=ring.residual,
                        position_threshold_px=p.pickup.position_px,stability_threshold_px=p.pick_uv.stability_px,
                        stable_count=len(candidates),spread_px=spread,image=frame.path,
                        duration_s=self._last_observation_metrics["duration_s"])
            self.context.log(f"[取件对中] {iteration+1}/{p.pickup.max_iterations} "
                f"误差={np.linalg.norm(error):.3f}px ({error[0]:+.3f}, {error[1]:+.3f}) "
                f"稳定帧={len(candidates)}/{p.pickup.stable_frames} 拟合残差={ring.residual:.3f}px")
            self.preview(node_id, frame, [center_pixel, target_pixel],
                         f"{p.name} 取料对中 {np.linalg.norm(error):.2f}px")
            if np.linalg.norm(error) <= p.pickup.position_px:
                stable.append(center_pixel.copy())
                stable = stable[-p.pickup.stable_frames:]
                last_ring = ring
                if (len(stable) >= p.pickup.stable_frames and
                        np.max(np.linalg.norm(stable - np.mean(stable, axis=0), axis=1)) <= p.pick_uv.stability_px):
                    self.save_keyframe(frame, "pick_aligned")
                    self.preview(node_id, frame, [center_pixel, target_pixel], "取件对中完成")
                    self.record("pick_aligned",iteration=iteration,error_px=error.tolist(),
                        stable_count=len(stable),spread_px=spread,position_threshold_px=p.pickup.position_px)
                    break
                self.context.wait(0 if self.context.is_virtual else p.pickup.settle_s)
                continue
            stable.clear()
            diagnostics={}
            delta = pick_control_step(error, jacobian, p.pickup, p.pick_uv,diagnostics=diagnostics)
            self.record("pick_control", iteration=iteration, delta_xy_mm=delta.tolist(),**diagnostics)
            self.context.log(f"[取件修正] ΔXY=({delta[0]:+.4f}, {delta[1]:+.4f})mm "
                f"增益={diagnostics['effective_gain']:.3f} 上限={diagnostics['step_limit_mm']:g}mm "
                f"限幅={'是' if diagnostics['step_limited'] else '否'}")
            target=self.guarded_delta(robot, start, delta, p.pickup, fixed_pose=start)
            if learning is not None:
                learning.moved(target)
        else:
            raise ServiceError("取料伺服未收敛，禁止磁吸")

        return last_ring

    def center_place(self, robot, picked):
        raise ServiceError("请使用 UVFourPointSession 或 UVSixPointSession 执行放置伺服")
