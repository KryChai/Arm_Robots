"""通过 OpenCV VideoCapture 采集 USB/UVC 相机的图像。"""

from __future__ import annotations

import cv2
import numpy as np

from loader_app.config.settings import USBCameraSettings
from loader_app.core.exceptions import CameraError
from loader_app.core.logger import get_logger
from loader_app.core.types import CameraKind
from loader_app.hardware.camera_base import BaseCamera

logger = get_logger(__name__)
USB_4K_SIZE = (3840, 2160)


class USBCamera(BaseCamera):
    kind = CameraKind.USB

    def __init__(self, settings: USBCameraSettings, *, image_size: tuple[int, int] | None = None) -> None:
        super().__init__(save_dir=settings.save_dir)
        self._settings = settings
        self._image_size = USB_4K_SIZE if image_size is None else image_size
        self._stream: cv2.VideoCapture | None = None
        self._manual_focus: int | None = None
        self._focus_mode_set = False

    @property
    def description(self) -> str:
        return f"USB 相机[序号 {self._settings.device_index}，后端 {self._settings.backend}]"

    def _do_open(self) -> None:
        self._settings.validate(self._image_size)
        backend = self._settings.backend
        api = cv2.CAP_ANY if backend == "auto" else getattr(cv2, f"CAP_{backend.upper()}")
        try:
            self._stream = cv2.VideoCapture(self._settings.device_index, api)
            if not self._stream.isOpened():
                raise CameraError(f"无法打开{self.description}，请检查序号、后端和设备占用")
            properties = []
            if self._image_size is not None:
                width, height = self._image_size
                properties.extend(((cv2.CAP_PROP_FRAME_WIDTH, width), (cv2.CAP_PROP_FRAME_HEIGHT, height)))
            if self._settings.fourcc:
                codec = (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self._settings.fourcc))
                # DirectShow 会在当前尺寸下应用 FOURCC，先请求尺寸。
                if self._stream.getBackendName() == "DSHOW":
                    properties.append(codec)
                else:
                    properties.insert(0, codec)
            for prop, value in properties:
                # 以后续实际图像为准，设备可能忽略属性请求。
                self._stream.set(prop, value)
            # 手动固定焦距：UVC 设备重连后焦距会复位，必须在每次打开时重新下发。
            if self._settings.focus >= 0:
                self._stream.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                self._stream.set(cv2.CAP_PROP_FOCUS, self._settings.focus)
        except cv2.error as exc:
            raise CameraError(f"打开或设置{self.description}失败: {exc}") from exc

    def _do_close(self) -> None:
        stream, self._stream = self._stream, None
        self._manual_focus = None
        self._focus_mode_set = False
        if stream is None:
            return
        try:
            stream.release()
        except cv2.error as exc:
            logger.warning("关闭%s失败: %s", self.description, exc)

    def set_manual_focus(self, value: int) -> bool:
        """Apply and verify a lens setting, returning whether it was reissued."""
        self.open()
        if self._manual_focus == value:
            return False
        self._manual_focus = None
        stream = self._stream
        try:
            if not self._focus_mode_set:
                if not stream.set(cv2.CAP_PROP_AUTOFOCUS, 0):
                    raise CameraError(f"{self.description}无法关闭自动对焦")
                self._focus_mode_set = True
            if not stream.set(cv2.CAP_PROP_FOCUS, value) or stream.get(cv2.CAP_PROP_FOCUS) != value:
                raise CameraError(f"{self.description}未确认手动对焦档位 {value}")
        except cv2.error as exc:
            raise CameraError(f"{self.description}设置手动对焦失败: {exc}") from exc
        self._manual_focus = value
        return True

    def focus_samples(self, count: int):
        """丢弃换焦缓冲后返回连续原图，用于同一档位的清晰度统计。"""
        self.open()
        try:
            for _ in range(self._settings.discard_frames):
                self._read_frame()
            for _ in range(count):
                yield self._read_frame()
        except cv2.error as exc:
            raise CameraError(f"{self.description}读取对焦样本失败: {exc}") from exc

    def _read_frame(self) -> np.ndarray:
        success, image = self._stream.read()
        if not success or image is None or image.size == 0 or image.ndim < 2:
            raise CameraError(f"{self.description}未读到有效图像")
        self._check_resolution(image)
        return image

    def _do_capture(self) -> np.ndarray:
        stream = self._stream
        if stream is None:
            raise CameraError(f"{self.description}未打开")
        try:
            # DirectShow 在取帧时才消费缓冲，丢弃帧也需要 read。
            for _ in range(self._settings.discard_frames + 1):
                success, image = stream.read()
                if not success or image is None or image.size == 0 or image.ndim < 2:
                    raise CameraError(f"{self.description}未读到有效图像")
            # 4K 流会间歇给出糊帧/暗帧，多取几帧后按梯度方差挑最清晰的一帧。
            self._check_resolution(image)
            best, best_score = image, _sharpness(image)
            for _ in range(self._settings.best_of_frames - 1):
                success, candidate = stream.read()
                if not success or candidate is None or candidate.size == 0 or candidate.ndim < 2:
                    continue
                self._check_resolution(candidate)
                score = _sharpness(candidate)
                if score > best_score:
                    best, best_score = candidate, score
            image = best
        except cv2.error as exc:
            raise CameraError(f"{self.description}读帧失败: {exc}") from exc
        self._check_resolution(image)
        return image

    def _check_resolution(self, image):
        height, width = image.shape[:2]
        if (width, height) != self._image_size:
            raise CameraError(
                f"{self.description}分辨率不一致，实拍 {width}×{height}，配置 {self._image_size[0]}×{self._image_size[1]}；禁止缩放图像冒充4K"
            )


def _sharpness(image: np.ndarray) -> float:
    """拉普拉斯方差，越小越模糊。仅评分副本缩小，返回的检测原图保持 4K。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    scale = min(1., 960 / max(gray.shape[:2]))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
