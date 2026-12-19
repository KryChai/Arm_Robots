"""真实采集与独立的离线投影场景；仿真反馈来自机器人实际位姿。"""
from __future__ import annotations
import math
import time
import cv2
import numpy as np
from loader_app.profile import waypoint_pose
from parameters import simulation as SIM
from loader_app.geometry import PlaneCamera, rotation
from loader_app.core.types import CameraKind, Detection, DetectionResult, Frame, Pose
from loader_app.hardware.camera_base import monotonic_timestamp
from loader_app.core.exceptions import ServiceError

def circle_points(center, radius, count, angle):
    angles = np.arange(count) * 2 * math.pi / count + angle
    return np.column_stack([center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles), np.full(count, center[2])])

class PickPlaceVision:

    def __init__(self, context, config, detect_image):
        self.context = context
        self.config = config
        self.detect_image = detect_image
        self.rectify = None
        self.apply_focus = None

    def capture_usb(self, calibration, *, stage=None):
        camera = self.context.get_camera(CameraKind.USB, image_size=calibration.image_size)
        if stage is not None and self.apply_focus is not None:
            self.apply_focus(camera, stage)
        return camera.capture(save=False)

    def world_ring(self, piece, stage):
        if stage == 'pick':
            pose = Pose.from_sequence(waypoint_pose(piece.pick_path[-1]))
            center = [pose.x + SIM.PICK_CENTER_OFFSET_XY_MM[0], pose.y + SIM.PICK_CENTER_OFFSET_XY_MM[1], piece.pick_calibration.plane_z_mm]
            angle = math.radians(SIM.PICK_PATTERN_ANGLE_DEG)
        else:
            pose = Pose.from_sequence(waypoint_pose(piece.transfer_path[-1]))
            center = [pose.x + SIM.BASE_CENTER_OFFSET_XY_MM[0], pose.y + SIM.BASE_CENTER_OFFSET_XY_MM[1], piece.place_calibration.plane_z_mm]
            angle = math.radians(SIM.BASE_PATTERN_ANGLE_DEG)
        return circle_points(center, piece.radius_mm, piece.expected_holes, angle)

    def observe(self, piece, stage, robot, *, on_capture=None):
        cal = piece.pick_calibration if stage == 'pick' else piece.place_calibration
        model = piece.pick_model if stage == 'pick' else piece.base_model
        policy = piece.pickup if stage == 'pick' else piece.alignment
        pose = robot.get_tcp_pose()
        if (stage != 'pick' and not self.context.is_virtual and cal.expected_tcp_offset
                and not np.allclose(robot.get_tcp_offset(), cal.expected_tcp_offset, atol=1e-06, rtol=0)):
            raise ServiceError('当前实际 TCP 与相机标定时的 TCP 不一致')
        if self.config.simulation:
            if not self.context.is_virtual:
                raise ServiceError('禁止真机使用合成视觉反馈')
            world = self.world_ring(piece, stage)
            pixels = PlaneCamera(cal).project(world, pose)
            image = np.full((cal.image_height, cal.image_width, 3), 35, dtype=np.uint8)
            detections = []
            for u, v in pixels:
                if 0 <= u < cal.image_width and 0 <= v < cal.image_height:
                    accepted = True
                    detections.append(Detection(float(u), float(v), 0.99, class_name=None))
                    cv2.circle(image, (round(u), round(v)), 5, (50, 230, 50) if accepted else (50, 50, 230), 2)
            frame = Frame(image, camera=CameraKind.USB, timestamp=monotonic_timestamp())
            result = DetectionResult(model, '离线合成场景', detections=detections)
        else:
            frame = self.capture_usb(cal, stage=stage)

        if self.rectify is not None:
            self.rectify(frame, result.detections if self.config.simulation else None)
        if on_capture is not None:
            on_capture(frame)
        if not self.config.simulation:
            if (frame.width, frame.height) != cal.image_size:
                raise ServiceError('相机实际分辨率与当前视觉配置不一致')
            result = self.detect_image(model, frame, policy.confidence)
        result.detections = [d for d in result.detections if d.confidence >= policy.confidence and np.isfinite([d.center_x, d.center_y, d.confidence]).all()]
        return (frame, result, pose)
