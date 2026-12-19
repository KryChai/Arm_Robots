"""全部螺孔检测框中心 + 最小二乘拟合圆接口。"""

from __future__ import annotations

import asyncio

import numpy as np
from fastapi import APIRouter, Depends, Query

from app.api.deps import get_model_manager, parse_image
from app.core import audit
from app.core.config import UNIFIED_MODEL
from app.core.logging import logger
from app.core.timing import current_timer, start_timer
from app.schemas.detection import ApiResponse, CircleFitResponse
from app.services import detection as detection_service
from app.services.model_manager import ModelManager

router = APIRouter(prefix="/api", tags=["拟合圆检测"])


async def _run_circle_fit(
    manager: ModelManager,
    class_name: str,
    image: np.ndarray,
    conf: float,
    task: str,
    noun: str = "螺孔",
) -> dict:
    timer = current_timer() or start_timer()
    key = UNIFIED_MODEL.key
    model_file = UNIFIED_MODEL.path.name
    data = None
    status = "error"
    try:
        with timer.measure("processing_total"):
            with timer.measure("predict"):
                result = await manager.predict_single_async(key, image, conf)
            class_id = (detection_service.class_ids_by_name(result.names)[class_name]
                        if result is not None else manager.class_id(class_name))
            data = await asyncio.to_thread(detection_service.build_circle_fit_data,
                                          result, conf, noun=noun, class_id=class_id)
        data.update(model_key=key, model_file=model_file,
                    request_id=audit.current_request_id())
        status = "ok" if data["fit_quality"]["valid"] else "rejected"
        with timer.measure("audit_write"):
            audit.log_detect(task, conf, data, timings=timer.as_dict())
        return data
    finally:
        quality = data["fit_quality"] if data is not None else {}
        log = logger.warning if status == "error" else logger.info
        log("整圈圆拟合 | rid=%s | %s | model=%s file=%s | conf=%.3f | "
            "图像=%dx%d | status=%s | 孔数=%s | reason=%s | rms_px=%s max_px=%s | 分段 %s",
            audit.current_request_id(), task, key, model_file, conf,
            image.shape[1], image.shape[0], status, quality.get("point_count", 0),
            quality.get("reason", ""), quality.get("residual_rms_px"),
            quality.get("residual_max_px"), timer.format())


@router.post(
    "/usb_hole7_on_table_circle_fit",
    summary="盖板工件 7mm 孔：输出检测框中心、整圈拟合参数与质量",
    response_model=CircleFitResponse,
)
async def usb_hole7_on_table_circle_fit(
    image: np.ndarray = Depends(parse_image),
    conf: float = Query(0.5, ge=0.0, le=1.0, description="检测置信度阈值 0~1"),
    manager: ModelManager = Depends(get_model_manager),
) -> ApiResponse:
    task = "usb_hole7_on_table_circle_fit"
    data = await _run_circle_fit(manager, "hole7_on_table", image, conf, task)
    return ApiResponse(task=task, data=data)


@router.post(
    "/hole7_mid_on_base_circle_fit",
    summary="盖板伺服放置目标：输出回转工件上的 7mm 孔与整圈拟合参数",
    response_model=CircleFitResponse,
)
async def hole7_mid_on_base_circle_fit(
    image: np.ndarray = Depends(parse_image),
    conf: float = Query(0.5, ge=0.0, le=1.0, description="检测置信度阈值 0~1"),
    manager: ModelManager = Depends(get_model_manager),
) -> ApiResponse:
    task = "hole7_mid_on_base_circle_fit"
    data = await _run_circle_fit(manager, "hole7_on_mid", image, conf, task)
    return ApiResponse(task=task, data=data)


@router.post(
    "/usb_hole11_on_table_circle_fit",
    summary="回转工件 11mm 孔：输出检测框中心、整圈拟合参数与质量",
    response_model=CircleFitResponse,
)
async def usb_hole11_on_table_circle_fit(
    image: np.ndarray = Depends(parse_image),
    conf: float = Query(0.5, ge=0.0, le=1.0, description="检测置信度阈值 0~1"),
    manager: ModelManager = Depends(get_model_manager),
) -> ApiResponse:
    task = "usb_hole11_on_table_circle_fit"
    data = await _run_circle_fit(manager, "hole11_on_table", image, conf, task)
    return ApiResponse(task=task, data=data)


@router.post(
    "/usb_base_hole_circle_fit",
    summary="回转工件伺服放置目标：输出基座孔与整圈拟合参数",
    response_model=CircleFitResponse,
)
async def usb_base_hole_circle_fit(
    image: np.ndarray = Depends(parse_image),
    conf: float = Query(0.5, ge=0.0, le=1.0, description="检测置信度阈值 0~1"),
    manager: ModelManager = Depends(get_model_manager),
) -> ApiResponse:
    task = "usb_base_hole_circle_fit"
    data = await _run_circle_fit(manager, "basehole", image, conf, task, noun="基座螺孔")
    return ApiResponse(task=task, data=data)
