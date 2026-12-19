"""检测服务客户端。

服务端约定（默认 http://127.0.0.1:8001）：
    POST /api/<model>?conf=<float>   multipart/form-data，文件字段名 file
    200 响应体 {"code": 200, "task": "...", "data": {...}}

data 有三种结构，由 ModelSpec.shape 决定解析方式，统一归一为
DetectionResult。
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from loader_app.config.settings import ServiceSettings
from loader_app.core.exceptions import ServiceError
from loader_app.core.logger import get_logger
from loader_app.core.types import CircleFit, Detection, DetectionResult
from loader_app.services.model_registry import ModelSpec, ResultShape, get_model

logger = get_logger(__name__)


class DetectionClient:
    """检测服务的 HTTP 客户端，线程安全性由调用方保证（每个执行线程一个实例）。"""

    def __init__(self, settings: ServiceSettings) -> None:
        self._settings = settings
        self._session = requests.Session()

    @property
    def base_url(self) -> str:
        return self._settings.base_url.rstrip("/")

    def close(self) -> None:
        self._session.close()

    def health(self) -> bool:
        """探测服务可用性。"""
        try:
            response = self._session.get(
                f"{self.base_url}/health", timeout=3.0)
        except requests.RequestException as exc:
            logger.warning("检测服务健康检查失败: %s", exc)
            return False
        return response.status_code == 200

    def detect_file(
        self,
        model_key: str,
        image_path: str,
        conf: Optional[float] = None,
    ) -> DetectionResult:
        """按图片路径调用检测接口。"""
        path = Path(image_path)
        if not path.is_file():
            raise ServiceError(f"待检测图片不存在: {path}")
        payload = path.read_bytes()
        return self._post(get_model(model_key), payload, path.name, conf)

    def detect_image(
        self,
        model_key: str,
        image: np.ndarray,
        conf: Optional[float] = None,
    ) -> DetectionResult:
        """按内存图像调用检测接口，内部编码为 JPEG 上传。"""
        ok, buffer = cv2.imencode(".jpg", image)
        if not ok:
            raise ServiceError("图像编码为 JPEG 失败")
        filename = f"frame_{int(time.time() * 1000)}.jpg"
        return self._post(
            get_model(model_key),
            buffer.tobytes(),
            filename,
            conf)

    def _post(
        self,
        model: ModelSpec,
        payload: bytes,
        filename: str,
        conf: Optional[float],
    ) -> DetectionResult:
        url = f"{self.base_url}{model.endpoint}"
        conf_value = self._settings.default_conf if conf is None else conf
        if not 0.0 <= conf_value <= 1.0:
            raise ServiceError(f"置信度阈值必须位于 0~1，收到 {conf_value}")

        attempts = max(1, self._settings.retries + 1)
        last_error: Optional[Exception] = None
        for attempt in range(1, attempts + 1):
            try:
                response = self._session.post(
                    url,
                    params={"conf": conf_value},
                    files={"file": (filename, payload, "image/jpeg")},
                    timeout=self._settings.timeout_s,
                )
            except requests.RequestException as exc:
                last_error = exc
                logger.warning("调用 %s 失败(第 %d/%d 次): %s",
                               url, attempt, attempts, exc)
                continue

            if response.status_code != 200:
                raise ServiceError(
                    f"调用 {url} 返回 {response.status_code}:"
                    f" {response.text[:300]}"
                )
            try:
                body = response.json()
            except ValueError as exc:
                raise ServiceError(f"调用 {url} 返回非 JSON 内容: {exc}") from exc

            result = self._parse(model, body)
            logger.info("检测完成 %s -> %s", model.label, result.summary())
            return result

        raise ServiceError(f"调用 {url} 失败: {last_error}")

    def _parse(self, model: ModelSpec,
               body: Dict[str, Any]) -> DetectionResult:
        """把服务端响应归一为 DetectionResult。"""
        if not isinstance(body, dict):
            raise ServiceError(f"响应体不是 JSON 对象: {type(body).__name__}")

        code = body.get("code", 200)
        if code != 200:
            raise ServiceError(f"服务端返回业务错误 code={code}: {body}")

        data = body.get("data")
        if not isinstance(data, dict):
            raise ServiceError(f"响应缺少 data 对象: {body}")

        result = DetectionResult(
            task=str(body.get("task", model.key)),
            message=str(data.get("msg", "")),
            raw=body,
        )

        if model.shape is ResultShape.BEST_POINT:
            best = data.get("max_conf_hole")
            if isinstance(best, dict):
                result.best = _to_detection(best)
                result.detections = [result.best]
        elif model.shape is ResultShape.CIRCLE_FIT:
            if data.get("coordinate_frame", "original_image_pixels") != "original_image_pixels":
                raise ServiceError("圆环检测需要使用原图像素坐标")
            holes = data.get("all_holes")
            if not isinstance(holes, list) or any(not isinstance(item, dict) for item in holes):
                raise ServiceError("圆环检测响应缺少有效的 data.all_holes")
            result.detections = [_to_detection(item) for item in holes]
            quality = data.get("fit_quality", {})
            if not isinstance(quality, dict):
                raise ServiceError("圆环检测响应的 fit_quality 必须是对象")
            circle = data.get("fit_circle")
            # 服务端没有给出有效圆时，仍保留孔位供各流程独立校验。
            if circle is not None and quality.get("valid", True):
                try:
                    result.circle = CircleFit(
                        center_x=float(circle["circle_center_x"]),
                        center_y=float(circle["circle_center_y"]),
                        radius=float(circle["radius"]),
                    )
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    raise ServiceError("服务返回的 fit_circle 缺少有效圆参数") from exc
            if result.detections:
                result.best = max(
                    result.detections,
                    key=lambda d: d.confidence)
        else:
            result.detections = [
                _to_detection(item)
                for item in data.get("detections", [])
                if isinstance(item, dict)
            ]
            if result.detections:
                result.best = max(
                    result.detections,
                    key=lambda d: d.confidence)

        result.fit_quality = data.get("fit_quality") or {}
        if result.circle is not None:
            values = [result.circle.center_x, result.circle.center_y, result.circle.radius]
            if not all(math.isfinite(v) for v in values) or result.circle.radius <= 0:
                raise ServiceError("服务返回无效圆心或半径")
        return result


def _to_detection(item: Dict[str, Any]) -> Detection:
    """解析单个检测项。

    置信度字段名在不同接口下为 conf 或 confidence，两者都接受。
    """
    try:
        confidence = item.get("confidence", item.get("conf", 0.0))
        return Detection(
            center_x=float(item["center_x"]),
            center_y=float(item["center_y"]),
            confidence=float(confidence),
            class_id=_optional_int(item.get("class_id")),
            class_name=item.get("class_name"),
            bbox_xyxy=_detection_box(item),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ServiceError(f"检测项结构不符合约定 {item}: {exc}") from exc


def _detection_box(item: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
    try:
        x1, y1, x2, y2 = (float(item[key]) for key in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _optional_int(value: Any) -> Optional[int]:
    return None if value is None else int(value)


def nearest_detection(
    detections: List[Detection], point: Tuple[float, float]
) -> Optional[Detection]:
    """返回距离 point 最近的检测目标，供 IBVS 选取参考点。"""
    if not detections:
        return None
    px, py = point
    return min(
        detections,
        key=lambda d: (d.center_x - px) ** 2 + (d.center_y - py) ** 2,
    )
