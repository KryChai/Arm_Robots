"""Physical rotations in a fixed, camera-oriented basis; SDK poses remain axis-angle."""
import cv2
import numpy as np

from loader_app.core.types import Pose
from loader_app.geometry import rotation


def rotation_matrix(pose):
    return rotation(Pose.from_sequence(pose))


def angular_distance(a, b):
    return float(np.linalg.norm(np.degrees(cv2.Rodrigues(rotation_matrix(b) @ rotation_matrix(a).T)[0])))


class RotationSpace:
    def __init__(self, origin, camera_rotation=None):
        camera_rotation = np.eye(3) if camera_rotation is None else np.asarray(camera_rotation, dtype=float)
        if (camera_rotation.shape != (3, 3) or not np.isfinite(camera_rotation).all()
                or not np.allclose(camera_rotation.T @ camera_rotation, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(camera_rotation), 1., atol=1e-6)):
            raise ValueError("camera_rotation must be a proper camera-to-TCP rotation")
        self.basis = rotation_matrix(origin) @ camera_rotation

    def apply(self, pose, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("expected two finite physical rotation increments")
        result = np.asarray(pose, dtype=float).copy()
        incremental = cv2.Rodrigues(np.deg2rad(self.basis[:, :2] @ action))[0]
        result[3:] = np.degrees(cv2.Rodrigues(incremental @ rotation_matrix(pose))[0].ravel())
        return result

    def delta(self, before, after):
        physical = np.degrees(cv2.Rodrigues(rotation_matrix(after) @ rotation_matrix(before).T)[0].ravel())
        return self.basis.T @ physical
