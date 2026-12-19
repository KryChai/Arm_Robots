"""跨层共享的数据类型。

这些类型是硬件层、服务层、算法层与工作流层之间的契约，不依赖任何
第三方 GUI 库，可在无界面环境下单独测试。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Sequence, Tuple

import numpy as np


class RunMode(str, Enum):
    """运行模式。

    REAL    连接真实硬件（USB 相机 / 机械臂）
    VIRTUAL 离线测试模式，相机读本地图片、机械臂用软件模拟器
    """

    REAL = "real"
    VIRTUAL = "virtual"

    @property
    def label(self) -> str:
        return "真机模式" if self is RunMode.REAL else "离线测试模式"


class RobotRole(str, Enum):
    LOADER = "loader"
    COLLABORATOR = "collaborator"


class CameraKind(str, Enum):
    """相机类型。"""

    USB = "usb"


@dataclass
class Frame:
    """一帧图像及其元数据。

    image     BGR 三通道或单通道灰度的 numpy 数组
    path      落盘路径，未落盘时为 None
    camera    产生该帧的相机类型
    timestamp 采集时刻的 Unix 时间戳
    """

    image: np.ndarray
    path: Optional[str] = None
    camera: Optional[CameraKind] = None
    timestamp: float = 0.0

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


@dataclass
class Pose:
    """SDK 原生位姿：XYZ 为 mm；rx/ry/rz 为轴角旋转向量分量，单位 deg。"""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    rz: float = 0.0

    def as_tuple(self) -> Tuple[float, float, float, float, float, float]:
        return (self.x, self.y, self.z, self.rx, self.ry, self.rz)

    def as_list(self) -> List[float]:
        return [self.x, self.y, self.z, self.rx, self.ry, self.rz]

    @classmethod
    def from_sequence(cls, values: Sequence[float]) -> "Pose":
        if len(values) != 6:
            raise ValueError(f"位姿必须是 6 个分量，收到 {len(values)} 个")
        return cls(*(float(v) for v in values))

    def offset_by(self, delta: "Pose") -> "Pose":
        """分量相加；旋转向量相加不代表旋转合成，伺服旋转使用 planar_delta。"""
        return Pose(
            self.x + delta.x,
            self.y + delta.y,
            self.z + delta.z,
            self.rx + delta.rx,
            self.ry + delta.ry,
            self.rz + delta.rz,
        )

    def __str__(self) -> str:
        return (
            f"X={self.x:.3f} Y={self.y:.3f} Z={self.z:.3f} "
            f"RX={self.rx:.3f} RY={self.ry:.3f} RZ={self.rz:.3f}"
        )


class MotionMode(str, Enum):
    """机械臂运动语义。

    ABSOLUTE 输入为基坐标系下的目标 TCP 位姿
    RELATIVE 输入为相对当前 TCP 位姿的增量
    """

    ABSOLUTE = "absolute"
    RELATIVE = "relative"


@dataclass
class Detection:
    """单个检测目标。"""

    center_x: float
    center_y: float
    confidence: float
    class_id: Optional[int] = None
    class_name: Optional[str] = None
    bbox_xyxy: Optional[Tuple[float, float, float, float]] = None

    @property
    def center(self) -> Tuple[float, float]:
        return (self.center_x, self.center_y)


@dataclass
class CircleFit:
    """最小二乘拟合圆。"""

    center_x: float
    center_y: float
    radius: float

    @property
    def center(self) -> Tuple[float, float]:
        return (self.center_x, self.center_y)


@dataclass
class DetectionResult:
    """检测服务的统一返回模型。

    服务端 /api/* 接口共有三种 data 结构，全部归一到这里：
      - max_conf_hole          -> best 单点
      - all_holes + fit_circle -> detections + circle
      - detections             -> detections（带 class_name 的是非判断）
    raw 保留原始 JSON，便于界面展示与排查。
    """

    task: str
    message: str = ""
    detections: List[Detection] = field(default_factory=list)
    best: Optional[Detection] = None
    circle: Optional[CircleFit] = None
    fit_quality: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    @property
    def count(self) -> int:
        return len(self.detections)

    def positive_count(self, threshold: float = 0.0) -> int:
        """统计 class_name == 'yes' 且置信度超过阈值的目标数量。"""
        return sum(
            1
            for d in self.detections
            if d.class_name == "yes" and d.confidence > threshold
        )

    def summary(self) -> str:
        parts = [f"任务={self.task}"]
        if self.message:
            parts.append(self.message)
        if self.detections:
            parts.append(f"目标数={len(self.detections)}")
        if self.best is not None:
            parts.append(
                f"最优点=({self.best.center_x:.1f}, {self.best.center_y:.1f})"
                f" conf={self.best.confidence:.3f}"
            )
        if self.circle is not None:
            parts.append(
                f"拟合圆心=({
                    self.circle.center_x:.1f}, {
                    self.circle.center_y:.1f})" f" r={
                    self.circle.radius:.1f}")
        return " | ".join(parts)


@dataclass
class ServoStep:
    """IBVS 一次迭代的完整记录，用于日志、曲线和收敛判断。"""

    index: int
    converged: bool
    error_x: float
    error_y: float
    error_theta_deg: float
    position_error: float
    dx_pixel: float = 0.0
    dy_pixel: float = 0.0
    dtheta_deg: float = 0.0
    dx_mm: float = 0.0
    dy_mm: float = 0.0
    drz_deg: float = 0.0

    def summary(self) -> str:
        return (
            f"#{self.index} 位置误差={self.position_error:.2f}px "
            f"角度误差={self.error_theta_deg:.3f}° "
            f"增量=({self.dx_mm:.3f}, {self.dy_mm:.3f})mm "
            f"{self.drz_deg:.3f}° "
            f"{'已收敛' if self.converged else '未收敛'}"
        )


@dataclass
class ServoResult:
    """一次伺服过程的最终结果。"""

    converged: bool
    iterations: int
    steps: List[ServoStep] = field(default_factory=list)
    final_pose: Optional[Pose] = None
    message: str = ""
