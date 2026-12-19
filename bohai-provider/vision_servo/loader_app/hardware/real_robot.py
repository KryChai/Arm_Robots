"""真机机械臂实现（珞石 cgxiapi）。

cgxiapi 与 basestruct 是平台相关的二进制扩展，仅在真正连接设备时导入，
使得没有 SDK 的开发机也能加载本模块并使用离线测试模式。
"""

from __future__ import annotations

import os
import sys
from ctypes import byref
from math import isfinite
from pathlib import Path
from threading import Lock
from typing import Any, List

from loader_app.config.settings import RobotSettings
from loader_app.core.exceptions import RobotError
from loader_app.core.logger import get_logger
from loader_app.core.types import Pose
from loader_app.hardware.robot_base import BaseRobot

logger = get_logger(__name__)

_SUCCESS = 0
_DLL_HANDLES: list[Any] = []
_SDK_LOAD_LOCK = Lock()


def _load_sdk(sdk_dir: str) -> tuple[Any, Any]:
    """导入 cgxiapi 与 basestruct。

    SDK 的 .so/.pyd 与 basestruct.py 位于同一目录，需要先加入 sys.path。
    动态库还依赖 LD_LIBRARY_PATH，若未配置这里给出明确提示。
    """
    directory = Path(sdk_dir).expanduser().resolve()
    try:
        with _SDK_LOAD_LOCK:
            if directory.is_dir() and str(directory) not in sys.path:
                sys.path.insert(0, str(directory))

            previous_dir = None
            if os.name == "nt" and directory.is_dir() and "cgxiapi" not in sys.modules:
                _DLL_HANDLES.append(os.add_dll_directory(str(directory)))
                # The Windows extension resolves cr_sdk.dll relative to the working directory during import.
                previous_dir = Path.cwd()
                os.chdir(directory)
            try:
                import basestruct  # noqa: PLC0415
                import cgxiapi  # noqa: PLC0415
            finally:
                if previous_dir is not None:
                    os.chdir(previous_dir)
    except (ImportError, OSError) as exc:
        hint = ""
        if os.name == "nt":
            hint = f"（需要与当前 Python 版本及位数匹配的 Windows cgxiapi.pyd 和依赖 DLL，目录: {directory}）"
        elif directory.is_dir() and str(directory) not in os.environ.get(
            "LD_LIBRARY_PATH", ""
        ):
            hint = (
                f"（提示：需要把 {directory} 加入 LD_LIBRARY_PATH，"
                "请在启动 Python 前设置该环境变量）"
            )
        raise RobotError(f"机械臂 SDK 加载失败: {exc}{hint}") from exc
    return cgxiapi, basestruct


class RealRobot(BaseRobot):
    """珞石机械臂真机控制。"""

    def __init__(self, settings: RobotSettings) -> None:
        super().__init__()
        self._settings = settings
        self._api: Any = None
        self._struct: Any = None
        self._handle: Any = None

    @property
    def connection_identity(self):
        return self._handle

    @property
    def description(self) -> str:
        return f"机械臂[{self._settings.ip}:{self._settings.port}]"

    def _do_connect(self) -> None:
        password = os.getenv("LOADER_ROBOT_PASSWORD")
        if not self._settings.ip or not password:
            raise RobotError("请先配置 LOADER_ROBOT_IP 和 LOADER_ROBOT_PASSWORD")
        self._api, self._struct = _load_sdk(self._settings.sdk_dir)
        result = self._api.cr_create_robot(
            self._settings.handle,
            self._settings.ip,
            self._settings.port,
            password,
        )
        if result[0].value != _SUCCESS:
            raise RobotError(
                f"连接 {self._settings.ip}:{self._settings.port} 失败，"
                f"错误码 {result[0].value}"
            )
        self._handle = result[1].value

    def _do_disconnect(self) -> None:
        if self._handle is None:
            return
        result = self._api.cr_destroy_robot(self._handle)
        self._handle = None
        if result.value != _SUCCESS:
            logger.warning("断开机械臂返回非零错误码 %s", result.value)

    def prepare(self) -> None:
        """复用已使能且空闲的机械臂，或执行故障复位、上电和使能。"""
        if not self.is_connected:
            self.connect()
        state = self._struct.RobotStateData()
        result = self._api.cr_get_robotStateData(self._handle, byref(state))
        self._check(result, "读取机械臂状态")
        modes = self._struct.RobotModes
        if not state.robotMoveStatus and state.robotMode.value in (modes.Enable, modes.ProgramStop):
            logger.info("机械臂已使能且空闲")
            return
        for name, call in (
            ("故障复位", self._api.cr_FaultReset),
            ("上电", self._api.cr_poweron),
            ("使能", self._api.cr_enable),
        ):
            result = call(self._handle)
            if result.value != _SUCCESS:
                raise RobotError(f"{name}失败，错误码 {result.value}")
            logger.info("机械臂%s成功", name)

    def get_tcp_pose(self) -> Pose:
        pose: List[float] = [0.0] * 6
        result = self._api.cr_get_tcpActualPose(self._handle, pose)
        if result.value != _SUCCESS:
            raise RobotError(f"读取 TCP 位姿失败，错误码 {result.value}")
        return Pose.from_sequence(pose)

    def _do_move_linear(
            self,
            target: Pose,
            speed: float,
            acc: float,
            block: bool) -> None:
        struct = self._struct
        para = struct.PointControlPara()
        para.coordinateType = struct.CoordinateType.baseCoordinate
        # tcpID=-1 表示使用下面的 tcpOffset 作为 TCP 偏移
        para.tcpID = -1
        para.tcpOffset = self.get_tcp_offset() if self._settings.use_active_tcp else (0.0,) * 6
        para.speed = (speed,) * 6
        para.acc = (acc,) * 6
        para.jerk = (0.0,) * 6
        para.coordinatePose = (0.0,) * 6
        para.pointTransType = struct.PointTransType.pointTransStop
        para.pointTransRadius = 0.0
        para.poseTranType = struct.PoseTranType.poseTranMoveToTargetPose
        para.motiontriggerMode = struct.MotiontriggerMode.MovetriggerbyOnlyRpc
        para.pose = target.as_tuple()

        result = self._api.cr_move_line(self._handle, para, 1 if block else 0)
        if result.value != _SUCCESS:
            raise RobotError(f"直线运动失败，错误码 {result.value}")

    def _check(self, result, action):
        code = result.value if hasattr(result, "value") else int(result)
        if code != _SUCCESS:
            raise RobotError(f"{action}失败，错误码 {code}")

    def get_tcp_offset(self):
        msg = self._struct.TCPMsg()
        self._check(self._api.cr_get_currentTCPmsg(self._handle, byref(msg)), "读取实际 TCP")
        return tuple(msg.tcpOffset)

    def set_digital_output(self, index, value):
        self._check(self._api.cr_set_configDigitalOut(self._handle, index, int(value)), "数字输出")

    def set_payload(self, index):
        self._check(self._api.cr_cfg_payload_active_set(self._handle, index), "负载切换")

    def move_joints(self, joints, *, speed=20.0, acc=50.0, block=True, virtual_pose=None):
        struct = self._struct
        para = struct.PointControlPara()
        para.jointpos = tuple(joints)
        para.pose = (0.0,)*6
        para.tcpOffset = (0.0,)*6
        para.tcpID = -1
        para.coordinateType = struct.CoordinateType.jointCoordinate
        para.coordinatePose = (0.0,)*6
        para.speed = (speed,)*6
        para.acc = (acc,)*6
        para.jerk = (0.0,)*6
        para.pointTransType = struct.PointTransType.pointTransStop
        para.pointTransRadius = 0
        para.poseTranType = struct.PoseTranType.poseTranMoveToTargetPose
        para.motiontriggerMode = struct.MotiontriggerMode.MovetriggerbyOnlyRpc
        if self.motion_observer is not None:
            self._observe_motion(speed, acc, block, joints=self.get_joint_positions())
        self._check(self._api.cr_move_joint(self._handle, para, 1 if block else 0), "关节运动")

    def get_joint_positions(self):
        positions = [0.0] * 6
        self._check(self._api.cr_get_jointActualPos(self._handle, positions), "读取关节位置")
        if not all(isfinite(angle) for angle in positions):
            raise RobotError("实际关节位置包含无效数值")
        return positions

    def move_tcp_joint(self, target, *, speed=20.0, acc=50.0, block=True):
        flange = [0.0]*6
        self._check(self._api.cr_TcpToFlangePose(target.as_list(), self.get_tcp_offset(), flange), "TCP转法兰")
        reference, solved = self.get_joint_positions(), [0.0]*6
        self._check(self._api.cr_kineInverse(self._handle, flange, reference, solved), "逆运动学")
        if not all(isfinite(angle) for angle in solved):
            raise RobotError("逆解结果包含无效关节角")
        self.move_joints(solved, speed=speed, acc=acc, block=block)
        return target

    def stop(self):
        with self._lifecycle_lock:
            if self.is_connected and self._handle is not None:
                self._check(self._api.cr_stop(self._handle), "运动停止")

    def power_off(self) -> None:
        """显式请求控制器断电。"""
        if self._handle is None:
            return
        result = self._api.cr_poweroff(self._handle)
        if result.value != _SUCCESS:
            raise RobotError(f"断电失败，错误码 {result.value}")

    def fault_reset(self) -> None:
        """故障复位（错误码 17/18 后主动恢复用）。"""
        if self._handle is None:
            return
        result = self._api.cr_FaultReset(self._handle)
        if result.value != _SUCCESS:
            raise RobotError(f"故障复位失败，错误码 {result.value}")

    def power_on(self) -> None:
        """上电（已上电时可能返回 17，可忽略）。"""
        if self._handle is None:
            return
        result = self._api.cr_poweron(self._handle)
        if result.value != _SUCCESS:
            raise RobotError(f"上电失败，错误码 {result.value}")

    def enable(self) -> None:
        """使能。"""
        if self._handle is None:
            return
        result = self._api.cr_enable(self._handle)
        if result.value != _SUCCESS:
            raise RobotError(f"使能失败，错误码 {result.value}")
