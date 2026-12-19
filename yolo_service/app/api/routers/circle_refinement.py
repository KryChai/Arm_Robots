"""Per-detection outer circle fitting, distinct from whole-pattern circle_fit."""
import asyncio
import logging

import numpy as np
from fastapi import APIRouter, Depends, Query

from app.api.deps import get_model_manager, parse_image
from app.core import audit
from app.core.config import UNIFIED_MODEL
from app.core.timing import current_timer, stage
from app.schemas.detection import ApiResponse
from app.schemas.circle_refinement import CircleRefinementResponse
from app.services.detection import parse_holes
from app.services.circle_refinement import build_circle_refinement_data

router = APIRouter(prefix="/api", tags=["螺孔外圈圆拟合精定位"])
logger = logging.getLogger(__name__)


async def _run(manager, class_name, image, conf, check_stability):
    endpoint = f"usb_{class_name}_circle_refine"
    with stage("predict"):
        result = await manager.predict_single_async(UNIFIED_MODEL.key, image, conf)
    with stage("detect_parse"):
        holes, _ = parse_holes(result, conf, class_name=class_name) if result is not None else ([], [])
    data = await asyncio.to_thread(build_circle_refinement_data, image, holes,
                                   check_stability, result is None)
    timer = current_timer()
    timings = timer.as_dict() if timer is not None else None
    with stage("audit_write"):
        audit.log_refine(endpoint, conf, data, timings)
    if timer is not None:
        summary = data.get("summary") or {}
        logger.info(
            "精确圆拟合 | rid=%s | %s | conf=%.2f | 稳定性=%s | 图像=%dx%d | "
            "孔数=%d(ok=%d review=%d failed=%d) | 分段 %s | 计数 %s",
            audit.current_request_id(), endpoint, conf,
            "on" if check_stability else "off",
            data["image_size"]["width"], data["image_size"]["height"],
            summary.get("detected", 0), summary.get("ok", 0),
            summary.get("review", 0), summary.get("failed", 0),
            timer.format(), timer.format_counts())
    return ApiResponse(task=endpoint, data=data)


@router.post("/usb_hole7_circle_refine", response_model=CircleRefinementResponse,
             summary="7 型：每个检测框扩大 10% 后拟合孔口外圈圆")
async def usb_hole7_circle_refine(
    image: np.ndarray = Depends(parse_image),
    conf: float = Query(.5, ge=0, le=1),
    check_stability: bool = Query(True, description="四方向 3px 框扰动质量检查；关闭时标为 review"),
    manager=Depends(get_model_manager),
):
    return await _run(manager, "hole7", image, conf, check_stability)


@router.post("/usb_hole11_circle_refine", response_model=CircleRefinementResponse,
             summary="11 型：每个检测框扩大 10% 后拟合孔口外圈圆")
async def usb_hole11_circle_refine(
    image: np.ndarray = Depends(parse_image),
    conf: float = Query(.5, ge=0, le=1),
    check_stability: bool = Query(True, description="四方向 3px 框扰动质量检查；关闭时标为 review"),
    manager=Depends(get_model_manager),
):
    return await _run(manager, "hole11", image, conf, check_stability)
