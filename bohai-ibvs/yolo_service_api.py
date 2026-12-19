"""Client wire protocol for the USB hole routes in yolo_service."""

import math
import mimetypes
from pathlib import Path
import re
from urllib.parse import urlsplit

import requests
from experiment_recording import current_recording


DEFAULT_DETECTION_URL = "http://127.0.0.1:8001/api/usb_hole11_detect"
HOLE_ROUTE = re.compile(r"usb_(hole7|hole11)_(detect|nearest_hole|track|circle_refine|ellipse_refine)")


class YoloProtocolError(RuntimeError):
    """The configured route or its response cannot be used for control."""


class YoloRequestError(RuntimeError):
    """A temporary server failure which may clear on a later frame."""


def usb_hole_endpoint(detection_url, operation):
    parts = urlsplit(detection_url)
    if (parts.scheme not in ("http", "https") or not parts.hostname
            or parts.path not in ("/api/usb_hole7_detect", "/api/usb_hole11_detect")):
        raise ValueError("YOLO_API_URL 必须指向 /api/usb_hole7_detect 或 /api/usb_hole11_detect")
    path = f"{parts.path.removesuffix('_detect')}_{operation}"
    return parts._replace(path=path, query="", fragment="").geturl()


def post_image(url, filename, content, *, params, timeout):
    mime_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    return requests.post(url, params=params, files={"file": (filename, content, mime_type)},
                         timeout=timeout)


def post_image_file(url, image_path, *, params, timeout):
    path = Path(image_path)
    context = current_recording()
    capture = context.matching_frame(path) if context is not None else None
    if capture is not None:
        return post_image(url, path.name, capture[2], params=params, timeout=timeout)
    with path.open("rb") as stream:
        return post_image(url, path.name, stream, params=params, timeout=timeout)


def read_yolo_response(response, url):
    status = response.status_code
    if status != 200:
        message = f"YOLO接口异常: HTTP {status}, URL={url}, 响应={response.text[:2000]}"
        if 400 <= status < 500 and status not in (408, 429):
            raise YoloProtocolError(message)
        raise YoloRequestError(message)

    try:
        payload = response.json()
    except ValueError as error:
        raise YoloProtocolError(f"YOLO响应不是有效 JSON: {response.text[:2000]}") from error
    if not isinstance(payload, dict):
        raise YoloProtocolError("YOLO响应格式错误：根节点应为对象")

    route = urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1]
    match = HOLE_ROUTE.fullmatch(route)
    # Older saved responses may omit task. When present, it must describe this route.
    if match and payload.get("code") == 200 and "task" in payload:
        model, operation = match.groups()
        expected = f"detect_best_{model}" if operation == "detect" else route
        if payload["task"] != expected:
            raise YoloProtocolError(f"YOLO响应 task={payload['task']!r}，预期 {expected!r}")
    return payload


def parse_hole_center(info):
    try:
        hole = tuple(float(info[key]) for key in ("center_x", "center_y", "conf"))
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise YoloProtocolError("YOLO孔洞数据缺少有效的 center_x、center_y 或 conf") from error
    if not all(math.isfinite(value) for value in hole) or not 0 <= hole[2] <= 1:
        raise YoloProtocolError("YOLO孔洞数据包含非有限坐标或无效置信度")
    return hole
