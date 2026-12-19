"""Backend ellipse-refine client. No image edges or ellipses are fitted here."""
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np
import requests

from loader_app.services.model_registry import find_model
from .features_geometry import finite, MeasurementError
from parameters.auto_cam_level import BBOX_EXPANSION_FRACTION, PERCEPTION_VERSION

ELLIPSE_ENDPOINT = "/api/usb_hole_ellipse_refine"
ELLIPSE_CLASSES = frozenset({
    "hole7", "bolt7", "hole11", "bolt11",
    "hole7_on_mid", "hole7_on_table", "hole11_on_table", "basehole",
})
_LEGACY_ELLIPSE_CLASSES = {
    "/api/usb_hole7_ellipse_refine": "hole7",
    "/api/usb_hole11_ellipse_refine": "hole11",
    "/api/usb_hole7_detect": "hole7",
    "/api/usb_hole11_detect": "hole11",
}
_MODEL_ELLIPSE_CLASSES = {
    "usb_hole7_on_table_circle_fit": "hole7_on_table",
    "usb_hole11_on_table_circle_fit": "hole11_on_table",
    "hole7_mid_on_base_circle_fit": "hole7_on_mid",
    "hole7_on_mid_circle_fit": "hole7_on_mid",
    "base_hole_circle_fit": "basehole",
}


def ellipse_class_for_model(model_key):
    model = find_model(model_key)
    if model is None:
        return None
    return _MODEL_ELLIPSE_CLASSES.get(model.key)


def ellipse_class_from_endpoint(endpoint):
    parts = urlsplit(endpoint)
    if parts.path == ELLIPSE_ENDPOINT:
        return None
    return _LEGACY_ELLIPSE_CLASSES.get(parts.path)


class EllipseArrayClient:
    def __init__(self, service, camera, count, endpoint, class_name=None):
        self.http = requests.Session()
        self.url = ellipse_refinement_url(service.base_url.rstrip('/') + endpoint)
        self.class_name = class_name or ellipse_class_from_endpoint(endpoint)
        if self.class_name not in ELLIPSE_CLASSES:
            self.close()
            raise ValueError(f"ellipse class_name must be one of {sorted(ELLIPSE_CLASSES)}")
        self.timeout = service.timeout_s
        self.camera, self.count = camera, count

    def close(self):
        self.http.close()

    def detect(self, image):
        if (image.shape[1], image.shape[0]) != self.camera.image_size:
            raise MeasurementError('ellipse image resolution differs from camera calibration')
        ok, encoded = cv2.imencode('.png', image)
        if not ok:
            raise MeasurementError('ellipse image encoding failed')
        response = self.http.post(self.url,
            params={'class_name': self.class_name, 'conf': .5, 'check_stability': 'true'},
            files={'file': ('frame.png', encoded.tobytes(), 'image/png')}, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        try:
            fits = parse_ellipses(payload, self.camera, self.count)
        except MeasurementError as exc:
            exc.payload = payload
            raise
        return np.array([f['center'] for f in fits]), np.array([f['diameter'] for f in fits]), payload

PERCEPTION_CONTRACT = PERCEPTION_VERSION


def ellipse_refinement_url(detect_url, override=None):
    parts = urlsplit(detect_url)
    inferred = _LEGACY_ELLIPSE_CLASSES.get(parts.path)
    if parts.path != ELLIPSE_ENDPOINT and inferred is None:
        raise ValueError("expected usb_hole_ellipse_refine or legacy hole7/hole11 endpoint URL")
    result = urlsplit(override) if override else parts
    if result.scheme not in ("http", "https") or not result.netloc or result.query or result.fragment:
        raise ValueError("ellipse endpoint must be an http(s) URL with no query/fragment")
    if result.path not in (ELLIPSE_ENDPOINT, *_LEGACY_ELLIPSE_CLASSES):
        raise ValueError("ellipse endpoint path is not supported by the backend")
    return urlunsplit(result._replace(path=ELLIPSE_ENDPOINT, query="", fragment=""))


def visualize_ellipse_payload(image, payload):
    """Draw backend detection boxes, fitted ellipses and review flags for diagnosis."""
    canvas = image.copy()
    data = payload.get('data', {}) if isinstance(payload, dict) else {}
    holes = (data.get('holes') or []) if isinstance(data, dict) else []
    review_count = 0
    for index, hole in enumerate(holes):
        if not isinstance(hole, dict):
            continue
        status = str(hole.get('status', 'unknown'))
        quality = hole.get('fit_quality') or {}
        flags = list(quality.get('flags') or [])
        if status != 'ok' or flags:
            review_count += 1
        if status == 'ok' and not flags:
            color = (0, 220, 0)
        elif status == 'review' or flags:
            color = (0, 165, 255)
        else:
            color = (0, 0, 255)
        box = hole.get('detection_bbox') or {}
        try:
            x1, y1 = int(round(float(box['x1']))), int(round(float(box['y1'])))
            x2, y2 = int(round(float(box['x2']))), int(round(float(box['y2'])))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        except (KeyError, TypeError, ValueError):
            x1 = y1 = 0
        ellipse = hole.get('ellipse') or {}
        try:
            a = float(ellipse['semi_major_axis_px'])
            b = float(ellipse['semi_minor_axis_px'])
            angle = float(ellipse['rotation_angle_deg'])
            cx = float(ellipse['center_x'])
            cy = float(ellipse['center_y'])
            cv2.ellipse(canvas, (int(round(cx)), int(round(cy))),
                        (max(1, int(round(a))), max(1, int(round(b)))),
                        angle, 0, 360, color, 2)
        except (KeyError, TypeError, ValueError):
            cx = cy = None
        label = f"#{index} {status}"
        if flags:
            label += " " + ",".join(str(flag) for flag in flags)
        origin = (max(0, int(cx) + 8) if cx is not None else x1 + 4, max(16, int(cy) - 8) if cy is not None else max(16, y1 - 4))
        cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color, 2, cv2.LINE_AA)
    summary = f"holes={len(holes)} review_or_bad={review_count}"
    cv2.rectangle(canvas, (0, 0), (min(canvas.shape[1], 900), 44), (0, 0, 0), -1)
    cv2.putText(canvas, summary, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 255) if review_count else (0, 255, 0), 2, cv2.LINE_AA)
    return canvas


def parse_ellipses(payload, camera, count):
    """Accept the entire ring or reject it; never skip a failed/review hole."""
    try:
        if not isinstance(payload, dict) or payload.get("code") != 200:
            raise ValueError("expected code=200")
        data = payload["data"]
        contract = dict(algorithm="polar_radial_algebraic_ellipse_v1",
                        center_definition="fitted_outer_ellipse_center",
                        coordinate_frame="original_image_pixels", units="px")
        if any(data.get(k) != v for k, v in contract.items()):
            raise ValueError("incompatible ellipse algorithm/coordinates/units")
        if (data["image_size"] != dict(zip(("width", "height"), camera.image_size))
                or data.get("check_stability") is not True
                or not np.isclose(float(data["bbox_expansion_fraction"]), BBOX_EXPANSION_FRACTION)):
            raise ValueError("image size, ROI or stability contract mismatch")
        holes = data["holes"]
        if not isinstance(holes, list) or len(holes) != count:
            raise ValueError("need complete holes ring; single-hole/all_holes response is insufficient")
        fits = []
        for hole in holes:
            quality = hole["fit_quality"]
            if (hole["status"] != "ok" or quality.get("valid") is not True
                    or quality.get("stability_checked") is not True or quality.get("flags") != []):
                raise ValueError(f"ellipse rejected: {hole['status']} {quality.get('flags')}")
            conf = float(hole["confidence"])
            center = finite([hole["center"][k] for k in ("x", "y")], (2,))
            box = finite([hole["detection_bbox"][k] for k in ("x1", "y1", "x2", "y2")], (4,))
            ellipse = hole["ellipse"]
            params = finite([ellipse[k] for k in ("center_x", "center_y", "semi_major_axis_px",
                            "semi_minor_axis_px", "rotation_angle_deg")], (5,))
            a, b, angle = params[2:]
            if (not np.isfinite(conf) or not .5 <= conf <= 1 or not 0 < b <= a <= max(camera.image_size)
                    or not np.allclose(params[:2], center, atol=1e-4, rtol=0)
                    or np.any(center < 0) or np.any(center >= camera.image_size)
                    or np.any(box[2:] <= box[:2]) or np.any(box[:2] < 0) or np.any(box[2:] > camera.image_size)
                    or np.any(center < box[:2]) or np.any(center > box[2:])
                    or not np.isclose(float(ellipse["major_axis_length_px"]), 2*a)
                    or not np.isclose(float(ellipse["minor_axis_length_px"]), 2*b)):
                raise ValueError("invalid ellipse centre/axes/bbox/confidence")
            # Only transform the backend's analytic ellipse, never refit edges.
            theta = np.arange(256)*2*np.pi/256
            phi = np.deg2rad(angle)
            R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
            outline = np.column_stack((a*np.cos(theta), b*np.sin(theta)))@R.T+center
            if np.any(outline < 0) or np.any(outline >= camera.image_size):
                raise ValueError("ellipse outline outside raw image")
            xy = camera.normalize(outline)
            xy -= xy.mean(axis=0)
            area = .5*abs(np.sum(xy[:, 0]*np.roll(xy[:, 1], -1)-xy[:, 1]*np.roll(xy[:, 0], -1)))
            diameter = float(2*np.sqrt(area/np.pi))
            if not np.isfinite(diameter) or diameter <= 0:
                raise ValueError("degenerate normalized ellipse area")
            fits.append(dict(center=center, axes=np.array([2*a, 2*b]), angle=float(angle),
                             diameter=diameter, quality=quality))
        return fits
    except (KeyError, TypeError, AttributeError, ValueError, OverflowError) as exc:
        raise MeasurementError(f"ellipse response rejected: {exc}") from exc
