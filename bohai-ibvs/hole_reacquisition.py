"""Image evidence for bounded-scale hole recovery; never estimates a robot Jacobian."""
import cv2
import numpy as np


def locate_same_hole(previous, current, center):
    """Return a verified original-pixel hint, or None on ambiguous/poor imagery.

    A scene homography handles camera motion; a warped local patch independently
    checks the target appearance. The scale bounds reject large appearance changes
    between frames, including those caused by a large height jump.
    """
    if previous.shape != current.shape:
        return None
    height, width = previous.shape[:2]
    scale = min(1.0, 1600.0 / width)
    def gray(frame):
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    old, new = gray(previous), gray(current)
    detector = cv2.SIFT_create(nfeatures=6000)
    k1, d1 = detector.detectAndCompute(cv2.resize(old, None, fx=scale, fy=scale), None)
    k2, d2 = detector.detectAndCompute(cv2.resize(new, None, fx=scale, fy=scale), None)
    if d1 is None or d2 is None or len(d2) < 2:
        return None
    pairs = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .65 * pair[1].distance]
    if len(matches) < 12:
        return None
    p1 = np.float32([k1[m.queryIdx].pt for m in matches]) / scale
    p2 = np.float32([k2[m.trainIdx].pt for m in matches]) / scale
    transform, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0)
    if transform is None or mask is None or not np.isfinite(transform).all():
        return None
    inliers = mask.ravel().astype(bool)
    if inliers.sum() < 12 or inliers.mean() < .4:
        return None
    # A small cluster on one screw must not establish motion for the whole scene.
    if np.min(np.ptp(p1[inliers], axis=0)) < min(150.0, min(height, width) / 4):
        return None
    projected = cv2.perspectiveTransform(np.float32([[center]]), transform)[0, 0]
    if not np.isfinite(projected).all():
        return None
    x, y = map(lambda value: int(round(float(value))), projected)
    radius, search = 60, 35
    if not radius + search <= x < width - radius - search or not radius + search <= y < height - radius - search:
        return None
    # Restrict scale change: this recovery cannot bridge an unverified Z handoff.
    source = np.float32([[center, (center[0] + 50, center[1]), (center[0], center[1] + 50)]])
    mapped = cv2.perspectiveTransform(source, transform)[0]
    lengths = np.linalg.norm(mapped[1:] - mapped[0], axis=1) / 50
    if np.any(lengths < .8) or np.any(lengths > 1.25):
        return None
    warped = cv2.warpPerspective(old, transform, (width, height))
    patch = warped[y-radius:y+radius+1, x-radius:x+radius+1]
    region = new[y-radius-search:y+radius+search+1, x-radius-search:x+radius+search+1]
    if np.std(patch) < 8:
        return None
    scores = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, point = cv2.minMaxLoc(scores)
    if not np.isfinite(score) or score < .75:
        return None
    alternatives = scores.copy()
    px, py = point
    alternatives[max(0, py-15):py+16, max(0, px-15):px+16] = -1
    if score - float(alternatives.max()) < .03:
        return None
    return np.array([x-search+px, y-search+py], dtype=float)
