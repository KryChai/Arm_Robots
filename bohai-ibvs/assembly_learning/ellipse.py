"""Use the backend's stable, raw-image ellipse centres for complete rings."""
import cv2
from pathlib import Path
import time
import numpy as np
from requests import RequestException

from experiment_recording import current_recording, record_request, unique_image_name
from yolo_service_api import YoloProtocolError, YoloRequestError, post_image, read_yolo_response, usb_hole_endpoint
from .geometry import finite, MeasurementError, complete_array


class EllipseArrayClient:
    def __init__(self, detection_url, camera, count, timeout=10):
        self.url = usb_hole_endpoint(detection_url, "ellipse_refine")
        self.timeout = timeout
        self.camera, self.count = camera, count

    def detect(self, image):
        if image.shape[1::-1] != self.camera.image_size:
            raise MeasurementError("原图分辨率与相机标定不一致")
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise MeasurementError("原图 PNG 编码失败")
        context = current_recording()
        path = None
        if context is not None:
            path = context.store_frame(image, Path("photo") / unique_image_name("ellipse", ".png"),
                                       encoded=encoded, role="ellipse")
        params = {"conf": .5, "check_stability": "true"}
        started = time.perf_counter()
        response, payload, failure = None, None, None
        try:
            response = post_image(self.url, "frame.png", encoded.tobytes(), params=params, timeout=self.timeout)
            payload = read_yolo_response(response, self.url)
        except (RequestException, YoloRequestError) as error:
            failure = error
            raise RuntimeError(f"完整孔环椭圆接口请求失败：{error}") from error
        except YoloProtocolError as error:
            failure = error
            raise
        finally:
            record_request(self.url, path, started, payload=payload, params=params, error=failure,
                           http_status=response.status_code if response is not None else None)
        fits = parse_ellipses(payload, self.camera, self.count)
        points = np.array([fit["center"] for fit in fits])
        complete_array(points, self.count, self.camera)
        return points, np.array([max(fit["axes"])/2 for fit in fits])


BBOX_EXPANSION_FRACTION = .10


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
