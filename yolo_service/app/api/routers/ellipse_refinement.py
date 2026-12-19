"""每个螺孔检测框外圈的椭圆拟合精定位接口。"""
import asyncio
from typing import Literal

import numpy as np
from fastapi import APIRouter, Depends, Query

from app.api.deps import get_model_manager, parse_image
from app.core import audit
from app.core.config import UNIFIED_MODEL
from app.schemas.detection import ApiResponse
from app.schemas.ellipse_refinement import EllipseRefinementResponse
from app.services.detection import parse_holes
from app.services.ellipse_refinement import build_ellipse_refinement_data

router = APIRouter(prefix="/api", tags=["螺孔外圈椭圆拟合精定位"])

EllipseClass = Literal[
    "hole7", "bolt7", "hole11", "bolt11",
    "hole7_on_mid", "hole7_on_table", "hole11_on_table", "basehole",
]


async def _run(manager, class_name, image, conf, check_stability):
    endpoint = "usb_hole_ellipse_refine"
    result = await manager.predict_single_async(UNIFIED_MODEL.key, image, conf)
    holes, _ = parse_holes(result, conf, class_name=class_name) if result is not None else ([], [])
    data = await asyncio.to_thread(build_ellipse_refinement_data, image, holes,
                                   check_stability, result is None)
    audit.log_refine(endpoint, conf, data)
    return ApiResponse(task=endpoint, data=data)


@router.post("/usb_hole_ellipse_refine", response_model=EllipseRefinementResponse,
             summary="按 class_name 选择孔类别：每个检测框扩大 10% 后拟合孔口外圈椭圆")
async def usb_hole_ellipse_refine(
    image: np.ndarray = Depends(parse_image),
    class_name: EllipseClass = Query(
        "hole7", description="要精定位的类别：hole7/bolt7/hole11/bolt11/hole7_on_mid/hole7_on_table/hole11_on_table/basehole",
    ),
    conf: float = Query(.5, ge=0, le=1),
    check_stability: bool = Query(True, description="四方向 3px 框扰动质量检查；关闭时标为 review"),
    manager=Depends(get_model_manager),
):
    return await _run(manager, class_name, image, conf, check_stability)
