"""孔位编号追踪接口。"""

from __future__ import annotations

import asyncio
from math import isfinite

import numpy as np
from fastapi import APIRouter, Depends, File, Query, UploadFile

from app.api.deps import get_model_manager, parse_image
from app.core import audit
from app.core.config import UNIFIED_MODEL
from app.core.exceptions import ServiceError
from app.core.logging import logger
from app.core.timing import StageTimings, clock_ns, current_timer
from app.schemas.detection import ApiResponse
from app.services.model_manager import ModelManager
from app.services.object_tracking import parse_track_objects
from app.services.ring_tracking import LOW_CONF, ring_tracker_registry

router = APIRouter(prefix="/api", tags=["孔位编号追踪"])


async def _parse_tracking_frame(file: UploadFile = File(..., description="上传图片")) -> tuple[np.ndarray, StageTimings]:
    timings = current_timer()
    if timings is None:
        timings = StageTimings()
    with timings.measure("image_read_decode_ms"):
        image = await parse_image(file)
    return image, timings


@router.post(
    "/usb_hole7_track",
    summary="圆环对齐后使用 ByteTrack 追踪孔位，仅返回 hole7",
    response_model=ApiResponse,
)
async def usb_hole7_track(
    frame: tuple[np.ndarray, StageTimings] = Depends(_parse_tracking_frame),
    conf: float = Query(0.5, ge=0.0, le=1.0, description="位姿估计和 ByteTrack 高分关联阈值 0~1"),
    session_id: str = Query("default", description="工件/任务标识，不同工件使用不同 id"),
    manager: ModelManager = Depends(get_model_manager),
) -> ApiResponse:
    return await _run_ring_track(manager, frame, conf, session_id, hole_size=7, model_key=UNIFIED_MODEL.key)


@router.post(
    "/usb_hole7_track/reset",
    summary="重置指定工件的孔位追踪状态（换新工件时调用）",
    response_model=ApiResponse,
)
async def usb_hole7_track_reset(
    session_id: str = Query("default", description="工件/任务标识"),
) -> ApiResponse:
    return await _reset_ring_track("usb_hole7", session_id)


@router.post(
    "/usb_hole11_track",
    summary="圆环对齐后使用 ByteTrack 追踪孔位，仅返回 hole11",
    response_model=ApiResponse,
)
async def usb_hole11_track(
    frame: tuple[np.ndarray, StageTimings] = Depends(_parse_tracking_frame),
    conf: float = Query(0.5, ge=0.0, le=1.0, description="位姿估计和 ByteTrack 高分关联阈值 0~1"),
    session_id: str = Query("default", description="工件/任务标识，不同工件使用不同 id"),
    manager: ModelManager = Depends(get_model_manager),
) -> ApiResponse:
    return await _run_ring_track(manager, frame, conf, session_id, hole_size=11, model_key=UNIFIED_MODEL.key)


async def _run_ring_track(
    manager: ModelManager,
    frame: tuple[np.ndarray, StageTimings],
    conf: float,
    session_id: str,
    *,
    hole_size: int,
    model_key: str,
) -> ApiResponse:
    namespace = f"usb_hole{hole_size}"
    task = f"{namespace}_track"
    bolt_kind = f"bolt{hole_size}"
    image, timings = frame
    candidate_conf = min(conf, LOW_CONF)
    status = "error"
    counts = {}
    try:
        with timings.measure("handler_ms"):
            with timings.measure("session_lookup_ms"):
                tracker = ring_tracker_registry.get(namespace, session_id)
            wait_started = clock_ns()
            async with tracker.request_lock:
                timings.record("session_wait_ms", wait_started)
                with timings.measure("yolo_predict_ms"):
                    result = await manager.predict_single_async(model_key, image, candidate_conf)
                speed = getattr(result, "speed", None)
                if isinstance(speed, dict):
                    for stage in ("preprocess", "inference", "postprocess"):
                        elapsed = speed.get(stage)
                        if isinstance(elapsed, (int, float)) and isfinite(elapsed) and elapsed >= 0:
                            timings.add_ms(f"yolo_{stage}_ms", float(elapsed))
                try:
                    objects = [] if result is None else parse_track_objects(
                        result, candidate_conf, hole_size=hole_size, timings=timings,
                    )
                except ValueError as exc:
                    raise ServiceError(str(exc)) from exc
                counts["bolt_candidates"] = sum(obj["kind"] == bolt_kind for obj in objects)
                counts["hole_candidates"] = len(objects) - counts["bolt_candidates"]
                counts["low_candidates"] = sum(obj["conf"] < conf for obj in objects)
                with timings.measure("track_ms"):
                    tracked_holes, tracked_bolts, circle = await asyncio.to_thread(tracker.update_frame,
                        objects, image.shape[1], image.shape[0], conf, bolt_kind=bolt_kind, timings=timings,
                        image=image,
                    )
                counts.update(tracker.diagnostics)
            counts["visible_holes"] = sum(not hole["missing"] for hole in tracked_holes)
            counts["missing_holes"] = len(tracked_holes) - counts["visible_holes"]
            counts["visible_bolts"] = sum(not bolt["missing"] for bolt in tracked_bolts)
            counts["missing_bolts"] = len(tracked_bolts) - counts["visible_bolts"]
            if result is None:
                status, msg = "no_model_result", "模型未返回检测结果"
            elif not objects:
                status, msg = "no_detections", "未检测到孔或螺栓"
            elif not tracked_holes and not tracked_bolts:
                status, msg = "ok", "无已确认的待追踪孔位或螺栓"
            elif circle is None:
                status, msg = "ok", "无法拟合圆，仅返回最近可见孔位或短时漏检孔位"
            else:
                status, msg = "ok", f"共追踪 {len(tracked_holes)} 个孔位，{len(tracked_bolts)} 个螺栓"
            data = {"msg": msg, "holes": tracked_holes, "bolts": tracked_bolts, "circle": circle}

        with timings.measure("audit_write_ms"):
            audit.log_tracking(task, conf, session_id, data, timings_ms=timings)
        return ApiResponse(task=task, data=data)
    finally:
        fields = " ".join([*(f"{key}={value}" for key, value in counts.items()),
                           *(f"{key}={value:.3f}" for key, value in timings.items())])
        log = logger.warning if status == "error" else logger.info
        log("rid=%s | %s timing session_id=%r status=%s | %s",
            audit.get_request_id(), task, session_id, status, fields)


@router.post(
    "/usb_hole11_track/reset",
    summary="重置指定工件的孔位追踪状态（换新工件时调用）",
    response_model=ApiResponse,
)
async def usb_hole11_track_reset(
    session_id: str = Query("default", description="工件/任务标识"),
) -> ApiResponse:
    return await _reset_ring_track("usb_hole11", session_id)


async def _reset_ring_track(namespace: str, session_id: str) -> ApiResponse:
    tracker = ring_tracker_registry.get(namespace, session_id)
    async with tracker.request_lock:
        tracker.reset()
    return ApiResponse(
        task=f"{namespace}_track_reset",
        data={"msg": "追踪状态已重置"},
    )
