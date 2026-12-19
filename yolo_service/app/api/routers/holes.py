"""单孔最高置信度检测接口。"""

from __future__ import annotations

import numpy as np
from fastapi import APIRouter, Depends, Query

from app.api.deps import get_model_manager, parse_image
from app.core import audit
from app.core.config import UNIFIED_MODEL
from app.schemas.detection import ApiResponse
from app.services import detection as detection_service
from app.services.model_manager import ModelManager

router = APIRouter(prefix="/api", tags=["孔位检测"])

# 主类别没有达标检测时，才回退到桌上工件的对应类别。
DETECT_FALLBACKS = {
    "hole7": ("hole7_on_table",),
    "hole11": ("hole11_on_table",),
}


@router.post(
    "/usb_hole7_detect",
    summary="上传图片获取置信度最高7号孔检测框中心点坐标（兼容 hole7_on_table）",
    response_model=ApiResponse,
)
async def usb_hole7_detect(
    image: np.ndarray = Depends(parse_image),
    conf: float = Query(0.5, ge=0.0, le=1.0, description="检测置信度阈值 0~1"),
    manager: ModelManager = Depends(get_model_manager),
) -> ApiResponse:
    result = await manager.predict_single_async(UNIFIED_MODEL.key, image, conf)
    data = detection_service.build_best_hole_data(
        result, conf, class_name="hole7", fallback_names=DETECT_FALLBACKS["hole7"],
    )
    audit.log_detect("detect_best_hole7", conf, data)
    return ApiResponse(task="detect_best_hole7", data=data)


@router.post(
    "/usb_hole11_detect",
    summary="上传图片获取置信度最高11号孔检测框中心点坐标（兼容 hole11_on_table）",
    response_model=ApiResponse,
)
async def usb_hole11_detect(
    image: np.ndarray = Depends(parse_image),
    conf: float = Query(0.5, ge=0.0, le=1.0, description="检测置信度阈值 0~1"),
    manager: ModelManager = Depends(get_model_manager),
) -> ApiResponse:
    result = await manager.predict_single_async(UNIFIED_MODEL.key, image, conf)
    data = detection_service.build_best_hole_data(
        result, conf, class_name="hole11", fallback_names=DETECT_FALLBACKS["hole11"],
    )
    audit.log_detect("detect_best_hole11", conf, data)
    return ApiResponse(task="detect_best_hole11", data=data)
