"""Outlier-resistant circle geometry used only by the ring tracker."""
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares

from app.services.detection import fit_circle


def radial_tolerance(radius):
    return max(3.0, 0.015 * radius)


def robust_circle(points):
    """RANSAC consensus followed by a geometric fit of the accepted points.

    Small rings exhaust the three-point samples; larger inputs use a bounded,
    reproducible sample. Returned inliers refer to the original input order.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    empty = np.zeros(len(points), dtype=bool)
    if len(points) < 3 or not np.isfinite(points).all():
        return None, empty
    count = len(points)
    if count <= 12:
        samples = combinations(range(count), 3)
    else:
        rng = np.random.default_rng(19)
        samples = (rng.choice(count, 3, replace=False) for _ in range(256))
    best, best_mask, best_score = None, empty, None
    minimum = max(3, int(np.ceil(0.6 * count)))
    for sample in samples:
        triangle = points[list(sample)]
        # Normalization avoids a global-coordinate condition number penalty.
        origin = triangle.mean(axis=0)
        xy = triangle - origin
        matrix = 2 * (xy[1:] - xy[0])
        if np.linalg.cond(matrix) > 100:
            continue
        center = np.linalg.solve(matrix, (xy[1:] ** 2).sum(axis=1) - (xy[0] ** 2).sum()) + origin
        radius = float(np.linalg.norm(triangle[0] - center))
        if radius <= 1 or not np.isfinite(radius):
            continue
        errors = np.abs(np.linalg.norm(points - center, axis=1) - radius)
        mask = errors <= radial_tolerance(radius)
        if mask.sum() < minimum:
            continue
        delta = points[mask] - center
        angles = np.sort(np.arctan2(delta[:, 1], delta[:, 0]))
        coverage = 2 * np.pi - np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max()
        if coverage < np.deg2rad(60):
            continue
        score = (int(mask.sum()), -float(np.mean(errors[mask] ** 2)))
        if best_score is None or score > best_score:
            best, best_mask, best_score = np.r_[center, radius], mask, score
    if best is None:
        return None, empty
    for _ in range(2):
        inliers = points[best_mask]
        initial = fit_circle(inliers)
        if initial[0] is None:
            return None, empty
        def residual(circle):
            return np.linalg.norm(inliers - circle[:2], axis=1) - circle[2]
        refined = least_squares(residual, initial, loss="soft_l1", f_scale=radial_tolerance(initial[2]), max_nfev=30)
        best = refined.x
        errors = np.abs(np.linalg.norm(points - best[:2], axis=1) - best[2])
        best_mask = errors <= radial_tolerance(best[2])
        if best_mask.sum() < minimum:
            return None, empty
    return best, best_mask
