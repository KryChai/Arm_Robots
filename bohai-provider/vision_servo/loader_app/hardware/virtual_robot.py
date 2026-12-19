"""模拟机械臂：内存中维护一个 6 维位姿状态的软件模拟器。

不连接任何硬件，运动指令直接更新内部位姿并记录轨迹，用于在本地完整
跑通工作流与 IBVS 闭环。
"""

from __future__ import annotations

import time
from typing import List

from loader_app.config.settings import VirtualRobotSettings
from loader_app.core.logger import get_logger
from loader_app.core.types import Pose
from loader_app.hardware.robot_base import BaseRobot

logger = get_logger(__name__)


class VirtualRobot(BaseRobot):
    """软件模拟机械臂。"""

    def __init__(self, settings: VirtualRobotSettings) -> None:
        super().__init__()
        self._settings = settings
        self._pose = Pose.from_sequence(settings.initial_pose)
        self._trajectory: List[Pose] = [self._pose]
        self.outputs: dict[int, bool] = {}
        self.payload: int = -1

    @property
    def description(self) -> str:
        return "模拟机械臂(软件模拟器)"

    @property
    def trajectory(self) -> List[Pose]:
        """返回自连接以来的位姿轨迹，首项为初始位姿。"""
        return list(self._trajectory)

    def _do_connect(self) -> None:
        self._pose = Pose.from_sequence(self._settings.initial_pose)
        self._trajectory = [self._pose]
        logger.info("模拟机械臂初始位姿: %s", self._pose)

    def _do_disconnect(self) -> None:
        logger.info("模拟机械臂最终位姿: %s", self._pose)

    def prepare(self) -> None:
        logger.info("模拟机械臂无需上电使能，跳过")

    def get_tcp_pose(self) -> Pose:
        return Pose.from_sequence(self._pose.as_list())

    def _do_move_linear(
            self,
            target: Pose,
            speed: float,
            acc: float,
            block: bool) -> None:
        # 用固定延时模拟运动耗时，让界面上的闭环节奏接近真机
        if block and self._settings.motion_delay_s > 0:
            time.sleep(self._settings.motion_delay_s)
        self._pose = target
        self._trajectory.append(target)
        logger.info(
            "模拟机械臂运动完成 (speed=%.1f acc=%.1f) -> %s", speed, acc, target
        )

    def set_digital_output(self, index: int, value: bool) -> None:
        self.outputs[index] = bool(value)

    def set_payload(self, index: int) -> None:
        self.payload = index

    def move_joints(self, joints, *, speed=20.0, acc=50.0, block=True, virtual_pose=None):
        if virtual_pose is None:
            raise ValueError("离线关节示教点需要对应 TCP 位姿")
        self.move(Pose.from_sequence(virtual_pose), speed=speed, acc=acc, block=block)

    def stop(self) -> None:
        logger.info("模拟机械臂已停止")

    def reset(self) -> None:
        """位姿复位到初始值。"""
        self._pose = Pose.from_sequence(self._settings.initial_pose)
        self._trajectory = [self._pose]
