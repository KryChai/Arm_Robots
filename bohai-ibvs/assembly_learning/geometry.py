"""Calibrated image coordinates and complete circular hole arrays."""
from dataclasses import dataclass

import cv2
import numpy as np


class MeasurementError(RuntimeError):
    """An observation cannot safely drive the robot."""


def finite(value, shape):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"expected finite array of shape {shape}")
    return result


@dataclass
class ImageFrame:
    """Raw image dimensions for pixel-domain modules."""
    image_size: object

    def __post_init__(self):
        size = finite(self.image_size, (2,))
        if np.any(size <= 0) or np.any(size != size.astype(int)):
            raise ValueError("invalid image dimensions")
        self.image_size = tuple(int(value) for value in size)


@dataclass
class CameraModel:
    K: object
    D: object
    image_size: object

    def __post_init__(self):
        self.K = finite(self.K, (3, 3))
        self.D = np.asarray(self.D, dtype=float).reshape(-1)
        size = finite(self.image_size, (2,))
        if (np.any(size <= 0) or np.any(size != size.astype(int))
                or self.D.size not in (4, 5, 8, 12, 14) or not np.isfinite(self.D).all()
                or self.K[0, 0] <= 0 or self.K[1, 1] <= 0
                or not np.allclose(self.K[2], [0, 0, 1])
                or self.K[0, 1] != 0 or self.K[1, 0] != 0):
            raise ValueError("invalid pinhole camera K/D/image_size")
        self.image_size = tuple(int(v) for v in size)

    def normalize(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if not np.isfinite(points).all():
            raise MeasurementError("nonfinite image points")
        return cv2.undistortPoints(points.reshape(-1, 1, 2), self.K, self.D).reshape(-1, 2)


def complete_array(points, count, camera):
    points = finite(points, (count, 2))
    if count < 6 or np.any(points < 0) or np.any(points >= camera.image_size):
        raise MeasurementError("need >=6 complete, visible ring centres inside raw image")
    distances = np.linalg.norm(points[:, None]-points[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    if distances.min() < 3:
        raise MeasurementError("duplicate/overlapping hole centres")
    xy = camera.normalize(points)
    singular = np.linalg.svd(xy-xy.mean(axis=0), compute_uv=False)
    if singular[-1] < 1e-4 or singular[-1]/singular[0] < .15:
        raise MeasurementError("degenerate or excessively tilted array")
    # Every hole in a perspective-projected circular array must be on its hull.
    if len(cv2.convexHull(xy.astype(np.float32))) != count:
        raise MeasurementError("array contains an interior outlier or missing ring geometry")
    return points, xy


def ring_points(count, radius_mm):
    if type(count) is not int or count < 6 or not np.isfinite(radius_mm) or radius_mm <= 0:
        raise ValueError("ring needs >=6 holes and a positive radius_mm")
    phase = np.arange(count)*2*np.pi/count
    return np.column_stack((radius_mm*np.cos(phase), radius_mm*np.sin(phase), np.zeros(count)))


def normal_error(normal):
    n = finite(normal, (3,))
    if np.linalg.norm(n) < 1e-12:
        raise ValueError("plane normal must be nonzero")
    n = n / np.linalg.norm(n)
    if n[2] < 0:
        n = -n
    cross = np.array([-n[1], n[0]])  # z_C cross n_C; radians
    sine = np.linalg.norm(cross)
    angle = float(np.arctan2(sine, n[2]))
    return cross * (angle/sine if sine > 1e-12 else 1.), n, angle


class PoseFeatures:
    def __init__(self, camera, count=8, radius_mm=40., method="pnp",
                 max_reprojection_px=2., ambiguity_px=.1, ambiguity_deg=2.):
        if method not in ("pnp", "homography"):
            raise ValueError("pose method must be pnp or homography")
        self.camera, self.count, self.method = camera, count, method
        self.model = ring_points(count, radius_mm)
        self.max_reprojection_px = float(max_reprojection_px)
        self.ambiguity_px, self.ambiguity_deg = float(ambiguity_px), float(ambiguity_deg)
        if not all(np.isfinite(x) and x > 0 for x in
                   (self.max_reprojection_px, self.ambiguity_px, self.ambiguity_deg)):
            raise ValueError("pose gates must be finite and positive")

    def __call__(self, points, diameters=None):
        pixels, xy = complete_array(points, self.count, self.camera)
        # Convex cyclic order is invariant to perspective. A cyclic shift only
        # changes the arbitrary in-plane phase, never the estimated normal.
        centered = xy-xy.mean(axis=0)
        angles = np.arctan2(centered[:, 1], centered[:, 0])
        order = np.argsort(angles)
        # Keep the arbitrary model phase near image +X. IPPE's conversion to
        # Rodrigues vectors is unstable at an exact pi in-plane rotation in
        # some OpenCV versions, including a perfectly frontoparallel ring.
        order = np.roll(order, -int(np.argmin(np.abs(angles[order]))))
        pixels, xy = pixels[order], xy[order]
        candidates = []
        if self.method == "pnp":
            result = cv2.solvePnPGeneric(self.model, pixels, self.camera.K, self.camera.D,
                                        flags=cv2.SOLVEPNP_IPPE)
            if not result[0]:
                raise MeasurementError("IPPE returned no pose")
            for rv, tv in zip(result[1], result[2]):
                # IPPE supplies both planar candidates; refine EACH against all
                # points before comparing them. This matters near a frontal view.
                rv, tv = cv2.solvePnPRefineLM(self.model, pixels, self.camera.K,
                                            self.camera.D, rv.copy(), tv.copy())
                candidates.append((cv2.Rodrigues(rv)[0], tv.reshape(3)))
        else:
            # H is fitted on UNDISTORTED normalized coordinates, so no K^-1
            # or lens-distortion correction is applied to it a second time.
            H, mask = cv2.findHomography(self.model[:, :2], xy, cv2.RANSAC,
                self.max_reprojection_px/max(self.camera.K[0, 0], self.camera.K[1, 1]))
            if H is None or mask is None or not mask.all():
                raise MeasurementError("homography rejected a ring correspondence")
            scale = 2/(np.linalg.norm(H[:, 0])+np.linalg.norm(H[:, 1]))
            if H[2, 2] < 0:
                scale = -scale
            a, b, t = scale*H[:, 0], scale*H[:, 1], scale*H[:, 2]
            U, _, Vt = np.linalg.svd(np.column_stack((a, b, np.cross(a, b))))
            R = U@np.diag([1., 1., np.linalg.det(U@Vt)])@Vt
            candidates.append((R, t))
        accepted = []
        for R, t in candidates:
            if not np.isfinite(np.r_[R.ravel(), t]).all():
                continue
            depth = (self.model@R.T+t)[:, 2]
            if np.min(depth) <= 0:
                continue
            projected = cv2.projectPoints(self.model, cv2.Rodrigues(R)[0], t,
                                         self.camera.K, self.camera.D)[0].reshape(-1, 2)
            residuals = np.linalg.norm(projected-pixels, axis=1)
            error, normal, angle = normal_error(R[:, 2])
            if residuals.max() <= self.max_reprojection_px and angle < np.deg2rad(60):
                accepted.append((float(np.sqrt(np.mean(residuals**2))), error, normal, angle, R, t))
        accepted.sort(key=lambda c: c[0])
        if not accepted:
            raise MeasurementError("pose failed depth/reprojection/tilt gates")
        best = accepted[0]
        for other in accepted[1:]:
            separation = np.rad2deg(np.arccos(np.clip(best[2]@other[2], -1, 1)))
            if other[0]-best[0] < self.ambiguity_px and separation > self.ambiguity_deg:
                raise MeasurementError("ambiguous planar PnP normals; improve view or use homography")
        return best[1], dict(normal=best[2].tolist(), tilt_deg=float(np.rad2deg(best[3])),
            reprojection_rms_px=best[0], R_CP=best[4].tolist(), t_CP_mm=best[5].tolist(),
            method=self.method, phase_is_arbitrary=True)
