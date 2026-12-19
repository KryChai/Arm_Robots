"""独立取放执行上下文。

上下文为节点提供共享资源（配置、检测客户端、机械臂、相机缓存）与回调
（日志与取消检查），使节点实现不必自己管理设备生命周期，同一
工作流内的多个节点也能复用同一台设备连接。
"""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Callable, Dict, List, Optional

from loader_app.config.settings import AppSettings
from loader_app.core.logger import get_logger
from loader_app.core.exceptions import RobotError
from loader_app.core.types import CameraKind, RunMode, RobotRole
from loader_app.hardware.camera_base import BaseCamera
from loader_app.hardware.camera_factory import create_camera
from loader_app.hardware.robot_base import BaseRobot
from loader_app.hardware.robot_factory import create_robot
from loader_app.services.detection_client import DetectionClient

logger = get_logger(__name__)

LogCallback = Callable[[str, str], None]


class ExecutionContext:
    """一次工作流运行期间的共享资源容器。

    设备按需惰性创建并缓存，run 结束时由 close() 统一释放。
    """

    def __init__(
        self,
        settings: AppSettings,
        log_callback: Optional[LogCallback] = None,
    ) -> None:
        self._settings = settings
        self._log_callback = log_callback
        self._cancel_event = threading.Event()
        self._cameras: Dict[tuple[CameraKind, str | None, tuple[int, int] | None], BaseCamera] = {}
        self._robots: Dict[RobotRole, BaseRobot] = {}
        self._cleanups: List[Callable[[], None]] = []
        self._cancel_callbacks: List[Callable[[], None]] = []
        self._client: Optional[DetectionClient] = None
        self._shared: Dict[str, object] = {}

    # ---------------- 基础属性 ----------------

    @property
    def settings(self) -> AppSettings:
        return self._settings

    @property
    def mode(self) -> RunMode:
        return self._settings.mode

    @property
    def is_virtual(self) -> bool:
        return self._settings.mode is RunMode.VIRTUAL

    @property
    def shared(self) -> Dict[str, object]:
        """节点之间的自由共享字典，用于传递非端口数据。"""
        return self._shared

    # ---------------- 取消控制 ----------------

    def request_cancel(self) -> None:
        self._cancel_event.set()
        for callback in list(self._cancel_callbacks):
            try:
                callback()
            except Exception as exc:
                self.log(f"停止设备失败: {exc}", level="ERROR")

    @property
    def cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def raise_if_cancelled(self) -> None:
        """在耗时循环中周期性调用，收到取消请求时中断执行。"""
        if self._cancel_event.is_set():
            raise ExecutionCancelled("用户已取消执行")

    # ---------------- 回调 ----------------

    def log(self, message: str, level: str = "INFO") -> None:
        logger.log(_level_value(level), message)
        if self._log_callback is not None:
            self._log_callback(level, message)

    # ---------------- 共享设备 ----------------

    def get_detection_client(self) -> DetectionClient:
        if self._client is None:
            self._client = DetectionClient(self._settings.service)
        return self._client

    def get_camera(
        self, kind: CameraKind, virtual_source: Optional[str] = None, *,
        image_size: tuple[int, int] | None = None,
    ) -> BaseCamera:
        """按 USB 请求尺寸或离线图源复用相机实例。"""
        requested_size = tuple(image_size) if image_size is not None and not self.is_virtual else None
        source = (virtual_source or None) if self.is_virtual else None
        cache_key = (kind, source, requested_size)
        camera = self._cameras.get(cache_key)
        if camera is None:
            camera = create_camera(self._settings, kind, virtual_source, image_size=requested_size)
            self._cameras[cache_key] = camera
            self.log(f"创建相机: {camera.description}")
        return camera

    def get_robot(self, prepare: bool = False, *, role: RobotRole = RobotRole.LOADER) -> BaseRobot:
        role = RobotRole(role)
        robot = self._robots.get(role)
        if robot is None:
            robot = create_robot(self._settings, role)
            self._robots[role] = robot
            self.log(f"创建机械臂 {role.value}: {robot.description}")
        if not robot.is_connected:
            robot.connect()
        if robot.connection_identity is not None and any(
            other is not robot and other.is_connected and
            other.connection_identity == robot.connection_identity
            for other in self._robots.values()
        ):
            # SDK returned an already-owned handle. Do not destroy it twice.
            robot._connected = False
            self._robots.pop(role, None)
            raise RobotError("SDK 为两台机械臂返回了同一句柄，禁止继续执行")
        if prepare:
            robot.prepare()
        return robot

    def add_cancel_callback(self, callback: Callable[[], None]) -> None:
        self._cancel_callbacks.append(callback)

    def add_cleanup(self, callback: Callable[[], None]) -> None:
        """工具清理先于机械臂断连，不自动关闭持件磁吸。"""
        self._cleanups.append(callback)

    def wait(self, seconds: float) -> None:
        """可取消的运动稳定/工具时序等待。"""
        if seconds < 0:
            raise ValueError("等待时间不能为负")
        if self._cancel_event.wait(seconds):
            self.raise_if_cancelled()

    # ---------------- 生命周期 ----------------

    def close(self) -> None:
        """释放本次运行占用的全部设备资源。"""
        errors: List[str] = []
        for camera in self._cameras.values():
            try:
                camera.close()
            except Exception as exc:  # noqa: BLE001 - 逐个释放，不因单点失败中断
                errors.append(f"关闭相机失败: {exc}")
        self._cameras.clear()

        for cleanup in reversed(self._cleanups):
            try:
                cleanup()
            except Exception as exc:
                errors.append(f"工具清理失败: {exc}")
        self._cleanups.clear()
        self._cancel_callbacks.clear()
        for robot in self._robots.values():
            try:
                robot.disconnect()
            except Exception as exc:
                errors.append(f"断开机械臂失败: {exc}")
        self._robots.clear()

        if self._client is not None:
            self._client.close()
            self._client = None

        for message in errors:
            self.log(message, level="WARNING")


class ExecutionCancelled(Exception):
    """用户主动取消执行。

    不属于 AppError，执行引擎单独处理为「已取消」而非「失败」。
    """


def _level_value(level: str) -> int:
    import logging  # noqa: PLC0415 - 仅此处需要

    return getattr(logging, level.upper(), logging.INFO)
