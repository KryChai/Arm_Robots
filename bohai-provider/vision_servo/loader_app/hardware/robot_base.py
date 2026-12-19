"""机械臂抽象接口。

真机实现基于珞石 cgxiapi，模拟实现是纯软件模拟器。IBVS 闭环只依赖
get_tcp_pose / move_linear 两个方法，因此两种实现可完全互换。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import threading

from loader_app.core.logger import get_logger
from loader_app.core.types import MotionMode, Pose

logger = get_logger(__name__)


class BaseRobot(ABC):
    """机械臂统一接口。

    典型使用顺序：connect() -> prepare() -> move_linear()* -> disconnect()。
    prepare() 负责故障复位、上电与使能，模拟实现为空操作。
    """

    def __init__(self) -> None:
        self._connected = False
        self._lifecycle_lock = threading.RLock()
        self.motion_observer = None

    def _observe_motion(self, speed, acc, block, *, joints=None):
        if self.motion_observer is not None:
            if not block:
                raise ValueError("记录返程路径时必须等待每段运动到位")
            self.motion_observer(self.get_tcp_pose(), joints, speed, acc)

    @property
    def connection_identity(self):
        return None

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    @abstractmethod
    def description(self) -> str:
        """人类可读的设备描述。"""

    @abstractmethod
    def _do_connect(self) -> None:
        """建立连接，失败抛 RobotError。"""

    @abstractmethod
    def _do_disconnect(self) -> None:
        """断开连接。"""

    @abstractmethod
    def prepare(self) -> None:
        """故障复位、上电、使能，使机械臂进入可运动状态。"""

    @abstractmethod
    def get_tcp_pose(self) -> Pose:
        """读取当前 TCP 位姿（基坐标系，mm / deg）。"""

    @abstractmethod
    def _do_move_linear(
            self,
            target: Pose,
            speed: float,
            acc: float,
            block: bool) -> None:
        """以直线插补运动到目标位姿。"""

    def set_digital_output(self, index: int, value: bool) -> None:
        raise NotImplementedError("机械臂不支持数字输出")

    def set_payload(self, index: int) -> None:
        raise NotImplementedError("机械臂不支持负载切换")

    def move_joints(self, joints, *, speed=20.0, acc=50.0, block=True, virtual_pose=None):
        raise NotImplementedError("机械臂不支持关节运动")

    def move_tcp_joint(self, target: Pose, *, speed=20.0, acc=50.0, block=True):
        """TCP目标经逆解执行；模拟器回退至位姿运动。"""
        return self.move(target, speed=speed, acc=acc, block=block)

    def stop(self) -> None:
        """硬件适配应提供显式运动停止。"""
        raise NotImplementedError("机械臂不支持运动停止")

    def connect(self) -> None:
        with self._lifecycle_lock:
            if self._connected:
                return
            self._do_connect()
            self._connected = True
            logger.info("机械臂已连接: %s", self.description)

    def disconnect(self) -> None:
        with self._lifecycle_lock:
            if not self._connected:
                return
            try:
                self._do_disconnect()
            finally:
                self._connected = False
                logger.info("机械臂已断开: %s", self.description)

    def move(
        self,
        pose: Pose,
        mode: MotionMode = MotionMode.ABSOLUTE,
        speed: float = 50.0,
        acc: float = 100.0,
        block: bool = True,
    ) -> Pose:
        """移动机械臂并返回实际下发的目标位姿。

        mode 为 RELATIVE 时先读取当前位姿再叠加增量，这也是 IBVS 闭环
        使用的方式。
        """
        if not self._connected:
            self.connect()

        if mode is MotionMode.RELATIVE:
            current = self.get_tcp_pose()
            target = current.offset_by(pose)
            logger.info("相对运动: 当前 %s -> 目标 %s", current, target)
        else:
            target = pose
            logger.info("绝对运动: 目标 %s", target)

        self._observe_motion(speed, acc, block)
        self._do_move_linear(target, speed=speed, acc=acc, block=block)
        return target

    def __enter__(self) -> "BaseRobot":
        self.connect()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.disconnect()
