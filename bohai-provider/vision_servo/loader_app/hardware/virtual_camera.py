"""本地相机实现。

离线测试模式下不连接任何硬件，图像来源由用户指定：
  - 指定单个文件：每次采集都返回该图片
  - 指定目录：按文件名排序依次返回，可循环

本地相机和 USB 相机使用同一份采集接口。
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
import numpy as np

from loader_app.core.exceptions import CameraError
from loader_app.core.logger import get_logger
from loader_app.core.types import CameraKind
from loader_app.hardware.camera_base import BaseCamera

logger = get_logger(__name__)

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class VirtualCamera(BaseCamera):
    """基于本地图片的本地相机。"""

    def __init__(
        self,
        source: str,
        kind: CameraKind = CameraKind.USB,
        loop: bool = True,
    ) -> None:
        # 本地相机直接复用源图片路径，不再重复落盘
        super().__init__(save_dir=None)
        self.kind = kind
        self._source = Path(source).expanduser()
        self._loop = loop
        self._files: List[Path] = []
        self._cursor = 0

    @property
    def description(self) -> str:
        return f"本地相机[{self.kind.value}] 图源={self._source}"

    @property
    def source(self) -> Path:
        return self._source

    @property
    def files(self) -> List[Path]:
        return list(self._files)

    def _do_open(self) -> None:
        if not self._source.exists():
            raise CameraError(f"本地相机图源不存在: {self._source}")

        if self._source.is_file():
            if self._source.suffix.lower() not in _IMAGE_SUFFIXES:
                raise CameraError(f"不支持的图片格式: {self._source.suffix}")
            self._files = [self._source]
        else:
            self._files = sorted(
                p
                for p in self._source.rglob("*")
                if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES
            )
            if not self._files:
                raise CameraError(f"本地相机图源目录中没有图片: {self._source}")

        self._cursor = 0
        logger.info("本地相机就绪，共 %d 张图片", len(self._files))

    def _do_close(self) -> None:
        self._files = []
        self._cursor = 0

    def _do_capture(self) -> np.ndarray:
        path = self._next_path()
        # 用 imdecode 读取，规避 OpenCV 对非 ASCII 路径的处理差异
        try:
            buffer = np.fromfile(str(path), dtype=np.uint8)
        except OSError as exc:
            raise CameraError(f"读取图片失败 {path}: {exc}") from exc
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if image is None:
            raise CameraError(f"图片解码失败: {path}")
        self._last_path = str(path.resolve())
        return image

    def _next_path(self) -> Path:
        if not self._files:
            raise CameraError("本地相机没有可用图片")
        if self._cursor >= len(self._files):
            if not self._loop:
                raise CameraError("本地相机图片已全部读取完毕")
            self._cursor = 0
        path = self._files[self._cursor]
        self._cursor += 1
        return path

    def capture(self, save: bool = True, tag: str = "frame"):  # noqa: ARG002
        """采集一帧。

        离线模式下 Frame.path 指向源图片本身，检测节点可直接用于上传，
        save 与 tag 参数为保持接口一致而保留。
        """
        frame = super().capture(save=False, tag=tag)
        frame.path = getattr(self, "_last_path", None)
        return frame

    def reset(self) -> None:
        """把播放游标复位到第一张图片。"""
        self._cursor = 0
