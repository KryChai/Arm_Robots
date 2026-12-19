"""Pixel-domain hole observations for focus search, independent of camera calibration."""
from pathlib import Path
import time

import cv2
import numpy as np
from requests import RequestException

from experiment_recording import current_recording, record_request, unique_image_name
from yolo_service_api import post_image, read_yolo_response, parse_hole_center, YoloProtocolError, YoloRequestError
from .geometry import MeasurementError


class DetectionArrayClient:
    def __init__(self, url, image_size, radius=24):
        self.url, self.image_size, self.radius = url, image_size, radius
        self.count = None

    def begin_search(self):
        """Keep count consistency within one search, allowing a new workpiece view."""
        self.count = None

    def detect(self, image):
        if image.shape[1::-1] != self.image_size:
            raise MeasurementError("搜焦图像分辨率与配置不同")
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise MeasurementError("无法编码搜焦图像")
        context = current_recording()
        path = None
        if context is not None:
            path = context.store_frame(image, Path("photo") / unique_image_name("focus_high", ".png"),
                                       encoded=encoded, role="focus_high")
        started = time.perf_counter()
        response, payload, error = None, None, None
        try:
            response = post_image(self.url, "focus.png", encoded.tobytes(), params={"conf": .5}, timeout=10)
            payload = read_yolo_response(response, self.url)
            data = payload["data"]
            holes = data.get("all_holes")
            if holes is None:
                holes = [] if data.get("max_conf_hole") is None else [data["max_conf_hole"]]
            if not isinstance(holes, list) or not holes:
                raise MeasurementError("搜焦图像未检测到目标孔")
            points, radii = [], []
            for hole in holes:
                u, v, confidence = parse_hole_center(hole)
                if not (0 <= u < self.image_size[0] and 0 <= v < self.image_size[1] and confidence >= .5):
                    raise MeasurementError("搜焦孔心或置信度无效")
                box = [hole.get(key) for key in ("x1", "y1", "x2", "y2")]
                radius = self.radius
                if all(value is not None for value in box):
                    x1, y1, x2, y2 = map(float, box)
                    if not np.isfinite([x1, y1, x2, y2]).all() or x2 <= x1 or y2 <= y1:
                        raise MeasurementError("搜焦检测框无效")
                    radius = max(x2-x1, y2-y1) / 2
                points.append([u, v])
                radii.append(radius)
            if self.count is not None and self.count != len(points):
                raise MeasurementError("搜焦期间可见孔数改变")
            self.count = len(points)
            return np.asarray(points), np.asarray(radii)
        except MeasurementError as caught:
            error = caught
            raise
        except YoloProtocolError as caught:
            error = caught
            raise
        except (RequestException, YoloRequestError) as caught:
            error = caught
            raise RuntimeError(f"搜焦检测请求失败: {caught}") from caught
        except (KeyError, TypeError, ValueError) as caught:
            error = caught
            raise MeasurementError(f"搜焦检测响应无效: {caught}") from caught
        finally:
            record_request(self.url, path, started, payload=payload, error=error,
                           http_status=response.status_code if response is not None else None)
