"""Session adapter: raw ellipse observations, SO(3) levelling and pickup XY handoff."""
import time
import json
from copy import copy

import cv2
import numpy as np

from loader_app.core.exceptions import ConfigError, ServiceError
from loader_app.core.types import CameraKind, Pose
from loader_app.geometry import PlaneCamera, rotation, rotation_distance_deg
from .control import Observation, RotationServo
from .ellipse_client import EllipseArrayClient, ellipse_class_for_model, visualize_ellipse_payload
from .focus_learning import learn_focus
from .features_geometry import MeasurementError
from .rotations import RotationSpace, angular_distance
from .pose_features import PoseFeatures
from .xy_cache import find_pickup_xy_state


class LevelRuntime:
    def __init__(self, session, stage='pick'):
        self.session, self.cfg = session, session.level_config
        self.stage = stage
        if stage == 'place':
            self.cfg = copy(self.cfg)
            self.cfg.data = dict(self.cfg.data)
            radius = session.piece.radius_mm if session.context.is_virtual else self.cfg.data['base_ring_radius_mm']
            endpoint = self.cfg.data['base_ellipse_endpoint']
            if not session.context.is_virtual and (not radius or not endpoint):
                raise ConfigError('六点放置调平需要底座椭圆接口和实测孔圈半径')
            self.cfg.data.update(ring_radius_mm=radius, ellipse_endpoint=endpoint)
            self.cfg.pose_feature = PoseFeatures(self.cfg.camera, session.piece.expected_holes, radius)
            if self.cfg.data['scheme'] == 'pose':
                self.cfg.feature = self.cfg.pose_feature
        self.frame_id = 0
        self.client = None
        if not session.context.is_virtual:
            model = session.piece.pick_model if stage == 'pick' else session.piece.base_model
            class_name = ellipse_class_for_model(model)
            if class_name is None:
                raise ConfigError(f'无法从检测模型推导椭圆类别: {model}')
            self.client = EllipseArrayClient(session.context.settings.service, self.cfg.camera,
                session.piece.expected_holes, self.cfg.data['ellipse_endpoint'], class_name)
            session.context.add_cleanup(self.client.close)

    def check_tool(self, robot):
        if not self.session.context.is_virtual and not np.allclose(
                robot.get_tcp_offset(), self.cfg.data['expected_tcp_offset'], atol=1e-6, rtol=0):
            raise ConfigError('自动调平的实测 TCP 与当前工具不一致')

    def move(self, values, *, speed=5., acc=5.):
        s = self.session
        s.context.raise_if_cancelled()
        robot = s.context.get_robot()
        self.check_tool(robot)
        target = Pose.from_sequence(values)
        s.record('level_motion_requested', target_pose=values, level_stage=self.stage, update_pose=False)
        robot.move_tcp_joint(target, speed=speed, acc=acc, block=True)
        s.check_pose(robot.get_tcp_pose(), target, xyz_tolerance=self.cfg.control.position_mm,
                     angle_tolerance=self.cfg.control.arrival_deg)
        s.context.wait(0 if s.context.is_virtual else self.cfg.data['settle_s'])
        s.record('level_motion_reached', actual_pose=robot.get_tcp_pose().as_list(), level_stage=self.stage)

    def move_along_normal(self, robot, z):
        from parameters import common as motion
        origin = robot.get_tcp_pose().as_list()
        heights = []
        if z < origin[2]:
            fast_end = min(origin[2], z + motion.Z_APPROACH_MM)
            height = origin[2]
            while height - fast_end > motion.Z_LINE_SEGMENT_MM:
                height -= motion.Z_LINE_SEGMENT_MM
                heights.append((height, True))
            if height - fast_end > 1e-9:
                heights.append((fast_end, True))
            heights.append((z, False))
        else:
            heights.append((z, True))
        for height, fast in heights:
            self.move(approach_pose(origin, float(height), self.cfg.camera_rotation).as_list(),
                speed=motion.Z_FAST_SPEED if fast else motion.Z_SPEED,
                acc=motion.Z_FAST_ACC if fast else motion.Z_ACC)

    def virtual_array(self, robot):
        s = self.session
        pose = robot.get_tcp_pose()
        calibration = s.piece.pick_calibration if self.stage == 'pick' else s.piece.place_calibration
        model = PlaneCamera(calibration)
        world = s.vision.world_ring(s.piece, self.stage)
        points = model.project(world, pose)
        # Project every physical circular rim; use the SAME world/TCP/camera transform.
        phase = np.arange(64) * 2*np.pi/64
        rim = np.column_stack((2*np.cos(phase), 2*np.sin(phase), np.zeros(64)))
        diameters = []
        for point in world:
            xy = self.cfg.camera.normalize(model.project(point + rim, pose))
            xy -= xy.mean(axis=0)
            area = .5*abs(np.sum(xy[:, 0]*np.roll(xy[:, 1], -1)-xy[:, 1]*np.roll(xy[:, 0], -1)))
            diameters.append(2*np.sqrt(area/np.pi))
        return points, np.array(diameters)

    def measure(self):
        s = self.session
        robot = s.context.get_robot()
        self.check_tool(robot)
        before = robot.get_tcp_pose().as_list()
        # Virtual projections may finish within one Windows monotonic clock tick.
        started = time.perf_counter() if s.context.is_virtual else time.monotonic()
        values, metadata = [], None
        for _ in range(self.cfg.data['samples']):
            s.context.raise_if_cancelled()
            image_path = None
            if s.context.is_virtual:
                points, diameters = self.virtual_array(robot)
                payload = {'source': 'synthetic_projection'}
            else:
                frame = s.context.get_camera(
                    CameraKind.USB, image_size=self.cfg.camera.image_size).capture(save=False)
                image_path = s.save_image(frame, f'level_{self.stage}_raw')
                try:
                    points, diameters, payload = self.client.detect(frame.image)
                except MeasurementError as exc:
                    if getattr(exc, 'payload', None) is not None:
                        self._save_review_payload(frame.image, exc.payload, exc)
                    raise
            feature, metadata = self.cfg.feature(points, diameters)
            values.append(feature)
            self.frame_id += 1
            s.record('level_frame', persist=False, image=image_path, feature=feature.tolist(),
                     points_uv=points.tolist(), diameters=diameters.tolist(), metadata=metadata,
                     backend_response=payload, frame_id=self.frame_id, level_stage=self.stage)
        after = robot.get_tcp_pose().as_list()
        self.check_tool(robot)
        if (np.linalg.norm(np.array(after[:3])-before[:3]) > self.cfg.control.position_mm
                or angular_distance(before, after) > self.cfg.control.arrival_deg):
            raise ServiceError('调平采图期间机器人发生移动')
        return Observation(np.median(values, axis=0), after, self.frame_id, started,
                           np.std(values, axis=0), metadata)

    def _save_review_payload(self, image, payload, reason):
        s = self.session
        directory = s.capture_dir
        directory.mkdir(parents=True, exist_ok=True)
        stem = f'ellipse_review_{self.stage}-{time.time_ns()}'
        annotated = visualize_ellipse_payload(image, payload)
        ok, buffer = cv2.imencode('.png', annotated)
        image_path = directory / f'{stem}.png'
        if ok:
            image_path.write_bytes(buffer.tobytes())
        json_path = directory / f'{stem}.json'
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
        data = payload.get('data', {}) if isinstance(payload, dict) else {}
        holes = (data.get('holes') or []) if isinstance(data, dict) else []
        summary = [
            {"index": hole.get("detection_index", index), "status": hole.get("status"),
             "flags": (hole.get("fit_quality") or {}).get("flags", [])}
            for index, hole in enumerate(holes) if isinstance(hole, dict)
        ]
        s.record('ellipse_review_visualized', image=str(image_path),
                 response_json=str(json_path), reason=str(reason), holes=summary)
        return image_path

    def rectified_camera(self):
        k = self.cfg.camera.K
        width, height = self.cfg.camera.image_size
        f = (k[0, 0] + k[1, 1]) / 2
        return np.array([[f, 0., width/2], [0., f, height/2], [0., 0., 1.]])

    def rectify(self, frame, detections=None):
        camera = self.cfg.camera
        new_k = self.rectified_camera()
        frame.image = cv2.undistort(frame.image, camera.K, camera.D, None, new_k)
        if detections:
            points = np.array([d.center for d in detections], dtype=float)
            points = cv2.undistortPoints(points.reshape(-1, 1, 2), camera.K, camera.D, P=new_k).reshape(-1, 2)
            for detection, point in zip(detections, points):
                detection.center_x, detection.center_y = map(float, point)
        return frame

    def plane_geometry(self, robot):
        self.check_tool(robot)
        before = robot.get_tcp_pose()
        if self.session.context.is_virtual:
            points, _ = self.virtual_array(robot)
        else:
            frame = self.session.context.get_camera(
                CameraKind.USB, image_size=self.cfg.camera.image_size).capture(save=False)
            self.session.save_image(frame, f'level_{self.stage}_final_geometry')
            points, _, _ = self.client.detect(frame.image)
        _, metadata = self.cfg.pose_feature(points)
        self.session.check_pose(robot.get_tcp_pose(), before,
            xyz_tolerance=self.cfg.control.position_mm, angle_tolerance=self.cfg.control.arrival_deg)
        self.check_tool(robot)
        if metadata['tilt_deg'] > 1.:
            raise ServiceError('最终几何复核倾角超过 1°，禁止交接伺服')
        return metadata

    def final_geometry(self, robot):
        # Pose scheme also supplies the metric distance for a measured magnet offset.
        metadata = self.plane_geometry(robot)
        camera_offset = self.cfg.camera_rotation.T @ self.cfg.offset
        t = np.array([0., 0., metadata['t_CP_mm'][2]]) - camera_offset
        target = self.rectified_camera() @ t
        target = target[:2]/target[2]
        if (not np.isfinite(target).all() or np.any(target < 0)
                or np.any(target >= self.cfg.camera.image_size)):
            raise ConfigError('磁吸偏置使目标离开视野')
        return target, metadata

    def calibrate_xy(self, robot):
        s, cfg = self.session, self.cfg
        origin = robot.get_tcp_pose()
        noises = []
        def center_measurement():
            self.check_tool(robot)
            before = robot.get_tcp_pose()
            centers = [s.observe_ring(s.piece, 'pick', robot)[3].center for _ in range(cfg.data['samples'])]
            s.check_pose(robot.get_tcp_pose(), before, xyz_tolerance=cfg.control.position_mm,
                         angle_tolerance=cfg.control.arrival_deg)
            self.check_tool(robot)
            noise = float(np.linalg.norm(np.std(centers, axis=0)))
            if noise > s.piece.pick_uv.stability_px:
                raise ServiceError('XY 标定孔心噪声超过稳定阈值')
            noises.append(noise)
            return np.median(centers, axis=0)
        baseline = center_measurement()
        samples = [(np.zeros(2), baseline)]
        amount = cfg.data['xy_probe_mm']
        for axis in (0, 1):
            for sign in (1, -1):
                target = Pose.from_sequence(origin.as_list())
                if axis == 0:
                    target.x += sign*amount
                else:
                    target.y += sign*amount
                self.move(target.as_list())
                actual = robot.get_tcp_pose()
                center = center_measurement()
                samples.append((np.array([actual.x-origin.x, actual.y-origin.y]), center))
                # A failed observation leaves the robot stopped for explicit recovery.
                self.move(origin.as_list())
                returned = center_measurement()
                if np.linalg.norm(returned-baseline) > max(1., s.piece.pick_uv.stability_px*3):
                    raise ServiceError('XY 探测返回图像不一致')
        q = np.array([q for q, _ in samples]); uv = np.array([v for _, v in samples])
        q -= q.mean(axis=0); uv -= uv.mean(axis=0)
        if np.linalg.svd(q, compute_uv=False)[-1] < amount:
            raise ServiceError('XY 实际探测位移不足')
        jacobian = np.linalg.lstsq(q, uv, rcond=None)[0].T
        singular = np.linalg.svd(jacobian, compute_uv=False)
        if (not np.isfinite(jacobian).all() or singular[-1]*amount < max(.1, 3*max(noises))
                or singular[0]/singular[-1] > min(200., s.piece.pick_uv.condition_max)):
            raise ServiceError('XY 探测信号不足或雅可比病态')
        if np.max(np.linalg.norm(uv-q@jacobian.T, axis=1)) > 1.:
            raise ServiceError('XY 雅可比拟合残差过大')
        s.record('level_xy_calibrated', jacobian=jacobian.tolist(), pose=origin.as_list(), units='px/mm')
        return jacobian

    def verify_destination(self):
        s, cfg = self.session, self.cfg
        if getattr(s, 'auto_level_destination_enabled', False):
            ensure_destination_levelled(s)
            return
        robot = s.robot('place')
        self.check_tool(robot)
        if s.data['pose'] is not None:
            s.check_pose(robot.get_tcp_pose(), Pose.from_sequence(s.data['pose']))
        s.data['active_step'] = 'verify_place_plane'
        s.save()
        try:
            if s.context.is_virtual:
                points = PlaneCamera(s.piece.place_calibration).project(
                    s.vision.world_ring(s.piece, 'place'), robot.get_tcp_pose())
                radius = s.piece.radius_mm
            else:
                if not cfg.data['base_ellipse_endpoint'] or not cfg.data['base_ring_radius_mm']:
                    raise ConfigError('缺少底座椭圆接口/实测孔圈半径')
                class_name = ellipse_class_for_model(s.piece.base_model)
                if class_name is None:
                    raise ConfigError(f'无法从底座检测模型推导椭圆类别: {s.piece.base_model}')
                client = EllipseArrayClient(s.context.settings.service, cfg.camera,
                    s.piece.expected_holes, cfg.data['base_ellipse_endpoint'], class_name)
                try:
                    learn_focus(self, robot, 'place_xy', client)
                    frame = s.context.get_camera(
                        CameraKind.USB, image_size=cfg.camera.image_size).capture(save=False)
                    s.save_image(frame, 'base_plane_raw')
                    points, _, payload = client.detect(frame.image)
                    s.record('base_plane_response', persist=False, backend_response=payload)
                finally:
                    client.close()
                radius = cfg.data['base_ring_radius_mm']
            _, geometry = PoseFeatures(cfg.camera, s.piece.expected_holes, radius)(points)
            if geometry['tilt_deg'] > 1.:
                raise ServiceError('底座平面与已持工件不平行，需要独立底座调平；禁止沿用平面放置流程')
            s.data['auto_level_destination'] = geometry
            s.data['active_step'] = None
            s.record('base_plane_verified', geometry=geometry)
        except BaseException as exc:
            s.data['blocked'] = True
            s.data['error'] = str(exc)
            s.cancel()
            s.record('base_plane_failed', error=str(exc))
            raise

    def run(self):
        s, cfg = self.session, self.cfg
        robot = s.robot('pick', movement=True)
        self.check_tool(robot)
        observation_pose = robot.get_tcp_pose().as_list()
        learn_focus(self, robot, 'pick_level', self.client)
        if s.context.is_virtual:
            perturbation = RotationSpace(robot.get_tcp_pose().as_list(), cfg.camera_rotation)
            self.move(perturbation.apply(robot.get_tcp_pose().as_list(), cfg.data['virtual_initial_tilt_deg']).tolist())
        def record_controller(event, **data):
            if 'phase' in data:
                data['level_phase'] = data.pop('phase')
            s.record('level_'+event, **json.loads(json.dumps(data, default=lambda value: value.tolist())))
        servo = RotationServo(self.measure, lambda: robot.get_tcp_pose().as_list(), self.move,
            cfg.tolerance, cfg.control, record=record_controller,
            clock=time.perf_counter if s.context.is_virtual else time.monotonic,
            camera_rotation=cfg.camera_rotation)
        levelled = servo.run()
        final_z = cfg.data['pickup_observe_z_mm']
        if final_z is not None:
            if final_z <= s.piece.pick_contact_z_mm or final_z > levelled[2]:
                raise ConfigError('取件观察高度应位于接触高度与调平观察高度之间')
            self.move_along_normal(robot, final_z)
        learn_focus(self, robot, 'pick_xy', self.client)
        target, geometry = self.final_geometry(robot)
        final_pose = robot.get_tcp_pose().as_list()
        # The final observed geometry identifies the pickup workpoint after any rotation or height change.
        s.data['auto_level_result'] = dict(signature=cfg.signature, levelled_pose=final_pose,
            observation_pose=observation_pose, target_uv=target.tolist(), geometry=geometry, status='identifying_xy')
        focus = s.data.get('focus_workpoints', {}).get('pick_xy')
        if focus is not None:
            s.data['auto_level_result']['focus'] = focus
        cached = find_pickup_xy_state(s, s.data['auto_level_result'])
        s.record('level_xy_handoff_started', old_xy_jacobian_discarded=cached is None)
        if cached is None:
            jacobian = self.calibrate_xy(robot)
        else:
            jacobian = cached.reference
            s.record('level_xy_reused', source_epoch=cached.epoch, pose=final_pose,
                     reference_jacobian=jacobian.tolist())
        s.data['auto_level_result'].update(status='ready', xy_jacobian=jacobian.tolist())
        s.record('level_pick_ready', result=s.data['auto_level_result'])

    def run_destination(self):
        """Level against the base ring while keeping the held-part UV reference frozen."""
        s, cfg = self.session, self.cfg
        robot = s.robot('place', movement=True)
        self.check_tool(robot)
        observation_pose = robot.get_tcp_pose().as_list()
        learn_focus(self, robot, 'place_level', self.client)
        if s.context.is_virtual:
            space = RotationSpace(observation_pose, cfg.camera_rotation)
            self.move(space.apply(observation_pose, cfg.data['virtual_initial_tilt_deg']).tolist())
        def record_controller(event, **data):
            if 'phase' in data:
                data['level_phase'] = data.pop('phase')
            s.record('base_level_'+event, **json.loads(json.dumps(data, default=lambda value: value.tolist())))
        servo = RotationServo(self.measure, lambda: robot.get_tcp_pose().as_list(), self.move,
            cfg.tolerance, cfg.control, record=record_controller,
            clock=time.perf_counter if s.context.is_virtual else time.monotonic, camera_rotation=cfg.camera_rotation)
        servo.run()
        learn_focus(self, robot, 'place_xy', self.client)
        geometry = self.plane_geometry(robot)
        s.data['auto_level_destination'] = dict(signature=cfg.signature, status='ready',
            observation_pose=observation_pose, levelled_pose=robot.get_tcp_pose().as_list(), geometry=geometry)
        # Existing XY/yaw probes must start afresh after changing the plane normal.
        s.data.pop('alignment', None)
        s.data.pop('uv_six_point', None)
        s.source_ring = None
        s._base_holes_ordered = None
        s.record('base_level_ready', result=s.data['auto_level_destination'])


def ensure_destination_levelled(session):
    if session.data['phase'] != 'above_base' or session.data.get('holding') is not True or session.data.get('blocked'):
        raise ServiceError('放置调平只允许在持件、未中断的底座观察位执行')
    robot = session.robot('place')
    if session.data['pose'] is not None:
        session.check_pose(robot.get_tcp_pose(), Pose.from_sequence(session.data['pose']))
    result = session.data.get('auto_level_destination', {})
    if result.get('status') == 'ready' and result.get('signature') == session.level_config.signature:
        session.check_pose(robot.get_tcp_pose(), Pose.from_sequence(result['levelled_pose']))
        return
    session.data['active_step'] = 'auto_level_place'
    session.save()
    try:
        runtime = LevelRuntime(session, stage='place')
        runtime.run_destination()
        session.data['active_step'] = None
        session.save()
    except BaseException as exc:
        session.data['blocked'] = True
        session.data['error'] = str(exc)
        session.cancel()
        session.record('base_level_failed', error=str(exc))
        raise


def ensure_levelled(session):
    if session.level_config is None or session.data.get('auto_level_result', {}).get('status') == 'ready':
        return
    if session.data['phase'] != 'pick_position' or session.data.get('holding') is not False or session.data.get('blocked'):
        raise ServiceError('自动调平只允许在空载、未中断的取件观察位执行')
    # Verify checkpoint before overwriting it or preparing the robot.
    robot = session.robot('pick')
    if session.data['pose'] is not None:
        session.check_pose(robot.get_tcp_pose(), Pose.from_sequence(session.data['pose']))
    session.data['active_step'] = 'auto_level'
    session.save()
    try:
        session.level_runtime.run()
        session.data['active_step'] = None
        session.save()
    except BaseException as exc:
        session.data['blocked'] = True
        session.data['error'] = str(exc)
        session.cancel()
        session.record('level_failed', error=str(exc))
        raise


def learned_xy(session, robot):
    if session.level_config is None:
        return np.asarray(session.piece.pick_uv.initial_jacobian, dtype=float)
    result = session.data.get('auto_level_result', {})
    if result.get('status') != 'ready' or result.get('signature') != session.level_config.signature:
        raise ServiceError('缺少当前配置的调平/XY 标定结果')
    reference = Pose.from_sequence(result['levelled_pose'])
    actual = robot.get_tcp_pose()
    if (abs(actual.z-reference.z) > session.level_config.control.position_mm
            or rotation_distance_deg(actual, reference) > session.level_config.control.arrival_deg):
        raise ServiceError('取件高度或姿态已改变，必须重新调平/辨识 XY')
    matrix = np.asarray(result.get('xy_jacobian'), dtype=float)
    if (matrix.shape != (2, 2) or not np.isfinite(matrix).all()
            or np.linalg.cond(matrix) > min(200., session.piece.pick_uv.condition_max)):
        raise ServiceError('会话中的 XY 雅可比无效，必须重新辨识')
    return matrix


def approach_pose(values, z, camera_rotation):
    pose = Pose.from_sequence(values)
    direction = rotation(pose) @ np.asarray(camera_rotation)[:, 2]
    if direction[2] >= -.2:
        raise ServiceError('工件法向未指向下方，不能使用绝对接触 Z')
    distance = (z-pose.z)/direction[2]
    pose.x += float(direction[0]*distance)
    pose.y += float(direction[1]*distance)
    pose.z = float(z)
    return pose
