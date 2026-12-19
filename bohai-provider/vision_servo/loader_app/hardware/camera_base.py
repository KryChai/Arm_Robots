"""相机抽象接口。

USB 相机与本地相机实现同一份接口，工作流节点
只依赖这份接口，从而在两种运行模式之间切换时无需改动业务代码。
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from loader_app.core.exceptions import CameraError
from loader_app.core.logger import get_logger
from loader_app.core.types import CameraKind, Frame

logger = get_logger(__name__)

_last_timestamp = 0.0


def monotonic_timestamp() -> float:
    """返回严格递增的帧时间戳，避免虚拟高速采集落在同一时钟刻度。"""
    global _last_timestamp
    now = time.time()
    if now <= _last_timestamp:
        now = _last_timestamp + 1e-6
    _last_timestamp = now
    return now


class BaseCamera(ABC):
    """相机统一接口。

    生命周期：open() -> capture()* -> close()。capture() 在未 open 时会
    自动 open，便于节点单独执行。实现类需保证 close() 可重复调用。
    """

    kind: CameraKind

    def __init__(self, save_dir: Optional[str] = None) -> None:
        self._opened = False
        self._save_dir = Path(save_dir) if save_dir else None

    @property
    def is_opened(self) -> bool:
        return self._opened

    @property
    @abstractmethod
    def description(self) -> str:
        """人类可读的设备描述，用于界面展示。"""

    @abstractmethod
    def _do_open(self) -> None:
        """打开设备，失败时抛 CameraError。"""

    @abstractmethod
    def _do_close(self) -> None:
        """关闭设备，实现内部需吞掉清理阶段的次要异常。"""

    @abstractmethod
    def _do_capture(self) -> np.ndarray:
        """采集一帧 BGR 或灰度图，失败时抛 CameraError。"""

    def open(self) -> None:
        if self._opened:
            return
        try:
            self._do_open()
        except BaseException:
            try:
                self._do_close()
            except Exception:
                pass
            raise
        self._opened = True
        logger.info("相机已打开: %s", self.description)

    def close(self) -> None:
        if not self._opened:
            return
        try:
            self._do_close()
        finally:
            self._opened = False
            logger.info("相机已关闭: %s", self.description)

    def capture(self, save: bool = True, tag: str = "frame") -> Frame:
        """采集一帧。

        save 为真且配置了保存目录时，图像按 {tag}_{时间戳}.jpg 落盘，
        并把绝对路径写入 Frame.path（检测服务需要文件上传）。
        """
        if not self._opened:
            self.open()
        image = self._do_capture()
        if image is None or image.size == 0:
            raise CameraError(f"{self.description} 采集到空图像")

        frame = Frame(image=image, camera=self.kind, timestamp=monotonic_timestamp())
        if save and self._save_dir is not None:
            frame.path = self._save_frame(image, tag)
        return frame

    def _save_frame(self, image: np.ndarray, tag: str) -> str:
        self._save_dir.mkdir(parents=True, exist_ok=True)
        ms = int(time.time() * 1000) % 1000
        filename = f"{tag}_{
            time.strftime('%Y%m%d_%H%M%S')}_{ms:03d}.jpg"
        path = self._save_dir / filename
        if not cv2.imwrite(str(path), image):
            raise CameraError(f"图像保存失败: {path}")
        logger.debug("图像已保存: %s", path)
        return str(path.resolve())

    def __enter__(self) -> "BaseCamera":
        self.open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
