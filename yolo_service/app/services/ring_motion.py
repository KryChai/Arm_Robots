"""Estimate inter-frame motion from texture on the target workpiece."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class RingAppearance:
    points: np.ndarray
    descriptors: np.ndarray | None


def describe_ring(image, center, radius):
    """Keep a bounded descriptor snapshot, never a full-resolution session image."""
    scale = min(1.0, 960.0 / max(image.shape[:2]))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.circle(mask, tuple(np.rint(np.asarray(center) * scale).astype(int)), max(1, round(1.3 * radius * scale)), 255, -1)
    orb = cv2.ORB_create(nfeatures=1400, fastThreshold=12)
    keypoints, descriptors = orb.detectAndCompute(gray, mask)
    points = np.array([key.pt for key in keypoints], dtype=float).reshape(-1, 2) / scale
    return RingAppearance(points, descriptors)


def estimate_motion(previous, current):
    """Return a checked current-from-previous similarity, or no motion evidence."""
    if previous is None or previous.descriptors is None or current.descriptors is None:
        return None, 0
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(previous.descriptors, current.descriptors, k=2)
    matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .7 * pair[1].distance]
    # A repeated feature may attract multiple queries; each target gets one vote.
    unique = {}
    for match in sorted(matches, key=lambda item: item.distance):
        unique.setdefault(match.trainIdx, match)
    matches = list(unique.values())
    if len(matches) < 10:
        return None, 0
    source = np.array([previous.points[m.queryIdx] for m in matches])
    target = np.array([current.points[m.trainIdx] for m in matches])
    matrix, mask = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC,
                                            ransacReprojThreshold=6, maxIters=1500,
                                            confidence=.995, refineIters=10)
    inliers = int(mask.sum()) if mask is not None else 0
    if matrix is None or inliers < 10 or inliers < .15 * len(matches):
        return None, inliers
    # Repeated hole/gear texture produces many false descriptor matches. A low
    # consensus fraction alone is not a failure; competing well-supported motion
    # hypotheses, however, cannot safely determine physical slot identity.
    remaining = ~mask.ravel().astype(bool)
    if inliers < .5 * len(matches) and remaining.sum() >= 10:
        alternative, alt_mask = cv2.estimateAffinePartial2D(source[remaining], target[remaining],
            method=cv2.RANSAC, ransacReprojThreshold=6, maxIters=1500, confidence=.995, refineIters=10)
        if alternative is not None and int(alt_mask.sum()) >= .8 * inliers:
            delta = np.arctan2(matrix[1, 0], matrix[0, 0]) - np.arctan2(alternative[1, 0], alternative[0, 0])
            delta = (delta + np.pi) % (2 * np.pi) - np.pi
            if abs(delta) > np.deg2rad(8):
                return None, inliers
    spread = np.linalg.svd(source[mask.ravel().astype(bool)] - source[mask.ravel().astype(bool)].mean(axis=0), compute_uv=False)
    scale = np.hypot(matrix[0, 0], matrix[1, 0])
    if not np.isfinite(matrix).all() or not .5 <= scale <= 2 or spread[-1] < 20:
        return None, inliers
    return matrix, inliers
