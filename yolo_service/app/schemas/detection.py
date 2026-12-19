"""接口请求/响应数据模型。"""

from __future__ import annotations

from typing import Any, List, Optional

from pydantic import BaseModel, Field


class Hole(BaseModel):
    """单个螺孔检测结果。"""

    conf: float = Field(..., description="置信度")
    center_x: float = Field(..., description="检测框中心 X 坐标")
    center_y: float = Field(..., description="检测框中心 Y 坐标")
    x1: float = Field(..., description="检测框左上角 X")
    y1: float = Field(..., description="检测框左上角 Y")
    x2: float = Field(..., description="检测框右下角 X")
    y2: float = Field(..., description="检测框右下角 Y")


class CircleFitEquation(BaseModel):
    """(x-h)^2+(y-k)^2=r_squared；x^2+y^2+D*x+E*y+F=0。"""

    h: float
    k: float
    r_squared: float
    D: float
    E: float
    F: float


class CircleFit(BaseModel):
    """最小二乘拟合圆结果。"""

    circle_center_x: float
    circle_center_y: float
    radius: float
    diameter: float
    equation: CircleFitEquation


class CircleFitQuality(BaseModel):
    valid: bool
    point_count: int
    reason: str
    residual_rms_px: float | None = None
    residual_max_px: float | None = None


class CircleFitParameters(BaseModel):
    class_id: int = Field(..., description="参与拟合的检测类别编号")
    min_points: int = Field(..., description="拟合所需最少孔位数")
    residual_max_radius_ratio: float = Field(..., description="最大径向残差/半径的拒绝阈值")


class CircleFitData(BaseModel):
    msg: str
    algorithm: str
    coordinate_frame: str = Field(..., description="圆参数与孔位均使用原图像素坐标")
    model_key: str
    model_file: str
    request_id: str
    all_holes: list[Hole]
    fit_circle: CircleFit | None
    fit_quality: CircleFitQuality
    fit_parameters: CircleFitParameters


class Detection(BaseModel):
    """通用目标检测结果（用于拧紧/对准判断）。"""

    class_id: int
    class_name: str
    confidence: float
    center_x: float
    center_y: float


class ApiResponse(BaseModel):
    """统一响应外壳。"""

    code: int = 200
    task: str
    data: Any = None


class HealthResponse(BaseModel):
    status: str = "ok"


class CircleFitResponse(ApiResponse):
    data: CircleFitData
