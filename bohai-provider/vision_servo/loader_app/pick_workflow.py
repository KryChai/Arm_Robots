"""盖板和回转工件共用的视觉伺服磁吸取件流程。

对中直接使用像素圆环与初始 XY 雅可比，不依赖相机内参或手眼变换。
对中稳定后额外采集一帧，复核对中并将孔中心以图像像素 (u, v) 保存为
本次运行目录的 captures/pick_holes_<时间>_uv.json，随后继续下降、磁吸和抬升。

"""
from __future__ import annotations

import argparse
import json
import signal
import time
from pathlib import Path

import cv2
import numpy as np
from loader_app.telemetry import add_telemetry_arguments, get_run_directory, start_telemetry, finish_telemetry, record_error

from parameters import common as COMMON
from parameters.build import add_position_preset_arguments, parse_points, default_paths

from loader_app.pick_uv import image_center, pick_target_uv
from loader_app.core.types import Pose
from loader_app.reporting import draw_detection_boxes
from loader_app.session import LoaderSession, STEPS, write_json  # noqa: E402


PICK_PRE_ALIGN_STEPS = {"move_pick", "detect_pick", "align_pick"}
PICK_FINISH_STEPS = {"descend_pick", "magnet_on", "lift_pick"}
PICK_PRE_ALIGN_PHASES = {"ready", "pick_position", "pick_observed", "pick_aligned"}


def save_uv_reference(session: LoaderSession, output_dir: Path | None = None, *, locked=False) -> Path:
    """Export under the same session lock used for motion/checkpoint changes."""
    output_dir = Path(output_dir).expanduser().resolve() if output_dir is not None else session.capture_dir
    if locked:
        return _save_uv_reference(session, Path(output_dir))
    with session.exclusive():
        result = _save_uv_reference(session, Path(output_dir))
        # An independently exported frame must be refreshed on a later descent.
        session._pick_reference_ready = False
        return result


def _save_uv_reference(session: LoaderSession, output_dir: Path) -> Path:
    """在已对中观察位重新取一帧，保存孔中心原始像素坐标。"""
    if session.data["phase"] != "pick_aligned" or session.data.get("blocked"):
        raise RuntimeError("只有未中断的已对中状态才能保存最终 UV 参考")
    session.context.raise_if_cancelled()
    robot = session.robot("pick")
    # 对中收敛后机械臂保持静止，最终留档帧仍受逐帧检测噪声影响。
    # 重拍几帧择优，避免把接近阈值的瞬时噪声误判为对中漂移；持续偏离才中止。
    frame = result = pose = ring = None
    error = None
    for _attempt in range(3):
        session.context.raise_if_cancelled()
        frame, result, pose, ring = session.observe_ring(
            session.piece, "pick", robot, capture_tag="pick_final")
        session.check_pose(pose, Pose.from_sequence(session.data["pick_aligned_pose"]))
        target_uv = pick_target_uv(frame.width, frame.height, session.data)
        error = ring.center - target_uv
        if np.linalg.norm(error) <= session.piece.pickup.position_px:
            break
    else:
        raise RuntimeError("最终留档帧圆心已偏离对中阈值，禁止下降")
    holes_uv = ring.holes.copy()
    expected = session.piece.expected_holes
    minimum = session.piece.min_required_holes
    if (holes_uv.ndim != 2 or holes_uv.shape[1] != 2 or not minimum <= len(holes_uv) <= expected
            or not np.isfinite(holes_uv).all()):
        raise RuntimeError(
            f"对中后孔位检测无效：期望 {minimum}~{expected} 个有限 UV 点，实际形状 {holes_uv.shape}"
        )

    ring_center_uv = ring.center.tolist()
    center_source = "client_pixel_ring_fit"

    timestamp = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1_000_000_000:09d}"
    output_path = output_dir / f"pick_holes_{timestamp}_uv.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 2,
        "stage": "phase1_pick_uv",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "coordinate_frame": "image_uv",
        "coordinate_unit": "pixel",
        "pixel_origin": "top_left",
        "axes": {"u": "right", "v": "down"},
        "session_id": session.data["session_id"],
        "piece_name": session.piece.name,
        "capture_mode": session.context.mode.value,
        "hole_count": expected,
        "reference_json": str(output_path.resolve()),
        "frame_timestamp": frame.timestamp,
        "image_path": frame.path,
        "image_size": {"width": int(frame.width), "height": int(frame.height)},
        "robot_pose_at_capture": pose.as_list(),
        "ring_center_uv": ring_center_uv,
        "ring_center_source": center_source,
        "holes_uv": holes_uv.tolist(),
        "radius_px": float(ring.radius),
        "fit_quality": {"max_radial_residual_px": float(ring.residual)},
        "target_uv": target_uv.tolist(),
        "image_geometry": "rectified" if session.level_config is not None else "raw",
        "auto_level_signature": session.level_config.signature if session.level_config is not None else None,
        "alignment_error_px": float(np.linalg.norm(error)),
        # 同时保留像素字段别名，便于读取导出的检测结果。
        "ring_center_px": ring_center_uv,
        "holes_px": holes_uv.tolist(),
    }

    # Raw image, annotation and coordinates all describe this exact final frame.
    artifact_frame = frame

    raw_path = output_path.with_name(output_path.stem + "_capture.png")
    overlay_path = output_path.with_name(output_path.stem + "_overlay.png")
    _write_png(raw_path, artifact_frame.image)
    overlay, _ = draw_detection_boxes(artifact_frame.image, result.detections)
    if overlay is None:
        overlay = _as_bgr(artifact_frame.image)
    for index, (u, v) in enumerate(holes_uv, 1):
        x, y = int(round(float(u))), int(round(float(v)))
        cv2.circle(overlay, (x, y), 8, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.drawMarker(overlay, (x, y), (0, 255, 0), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
        label = f"H{index:02d}"
        cv2.putText(
            overlay, label, (x + 10, max(18, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA,
        )

    cx, cy = ring_center_uv
    center_xy = (int(round(cx)), int(round(cy)))
    cv2.drawMarker(overlay, center_xy, (0, 165, 255), cv2.MARKER_TILTED_CROSS, 20, 2, cv2.LINE_AA)
    panel_x, panel_y = 12, 12
    panel_width = min(max(220, int(artifact_frame.width * 0.32)), artifact_frame.width - 24, 360)
    panel_height = min(82 + len(holes_uv) * 19, artifact_frame.height - 24)
    shade = overlay.copy()
    cv2.rectangle(
        shade, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height),
        (0, 0, 0), cv2.FILLED,
    )
    overlay = cv2.addWeighted(shade, 0.72, overlay, 0.28, 0)
    cv2.putText(
        overlay, "Saved screw-hole coordinates (image UV, px)", (panel_x + 8, panel_y + 21),
        cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1, cv2.LINE_AA,
    )
    cv2.putText(
        overlay, f"C: ({cx:.1f}, {cy:.1f})", (panel_x + 8, panel_y + 45),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 165, 255), 1, cv2.LINE_AA,
    )
    for index, (u, v) in enumerate(holes_uv, 1):
        y = panel_y + 68 + (index - 1) * 19
        if y > panel_y + panel_height - 5:
            break
        cv2.putText(
            overlay, f"H{index:02d}: ({u:.1f}, {v:.1f})", (panel_x + 8, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA,
        )
    _write_png(overlay_path, overlay)

    payload["artifact_capture_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    payload["artifact_capture_image_path"] = str(raw_path)
    payload["annotated_image_path"] = str(overlay_path)
    _write_json_atomic(output_path, payload)
    session.data["pick_uv_reference"] = payload
    session.record(
        "pick_uv_artifacts_saved",
        coordinate_frame="image_uv",
        coordinate_unit="pixel",
        uv_reference_json=str(output_path),
        capture_image=str(raw_path),
        annotated_image=str(overlay_path),
        hole_count=len(holes_uv),
        center_uv=ring_center_uv,target_uv=payload["target_uv"],
        error_px=error.tolist(),
        pose=pose.as_list(),radius_px=ring.radius,fit_residual_px=ring.residual,
    )
    session._pick_reference_ready = True

    print(f"[OK] 图像 UV 参考已保存：{output_path}")
    print(f"[OK] 拍摄原图已保存：{raw_path}")
    print(f"[OK] UV 标注中间图已保存：{overlay_path}")
    print(f"     圆心 UV: ({ring_center_uv[0]:.2f}, {ring_center_uv[1]:.2f}) px")
    print(f"     螺孔数: {len(holes_uv)}")
    return output_path


def _write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_png(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"照片编码失败：{path}")
    path.write_bytes(encoded.tobytes())


def _as_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image.copy()
    raise RuntimeError(f"不支持的照片格式，无法标注 UV 坐标：{image.shape}")


def run_pick_phase(session: LoaderSession, output_dir: Path | None = None, *, locked=False,
                   lift_z_mm: float | None = None) -> Path:
    if not locked:
        with session.exclusive():
            return run_pick_phase(session, output_dir, locked=True, lift_z_mm=lift_z_mm)

    if session.data.get("blocked"):
        raise RuntimeError("会话处于中断待核查状态；请先检查现场并恢复会话")
    phase = session.data["phase"]
    if phase not in PICK_PRE_ALIGN_PHASES:
        raise RuntimeError(
            f"第一阶段 UV 入口需要处于取件对中前或对中完成状态，当前阶段为 {phase}；"
            "请使用新的会话文件启动"
        )

    # 使用与原流程相同的 move_pick -> detect_pick -> align_pick 步骤和控制器。
    # 从已对中检查点恢复时，重跑原对中步骤以先校验位姿并重新确认收敛。
    if phase == "pick_aligned":
        session._run_step("align_pick")
    while session.data["phase"] != "pick_aligned":
        step = session.next_step
        if step not in PICK_PRE_ALIGN_STEPS:
            raise RuntimeError(f"当前会话无法继续取件对中，下一步为 {step}")
        session._run_step(step)

    reference_path = save_uv_reference(session, output_dir, locked=True)
    session._run_step("descend_pick")

    # 保存 UV 后继续原有第一阶段：接触、磁吸、抬升。
    if lift_z_mm is not None:
        session.data["pick_clearance_z"] = lift_z_mm
    while session.data["phase"] != "holding_lifted":
        step = session.next_step
        if step not in PICK_FINISH_STEPS:
            raise RuntimeError(f"当前会话无法完成取件，下一步为 {step}")
        session._run_step(step)
    return reference_path


def main(argv=None, *, configuration_paths=default_paths, default_piece=COMMON.PIECE_NAME,
         real_lift_z_mm=None) -> int:
    parser = argparse.ArgumentParser(description="第一阶段取件并保存图像 UV 螺孔坐标")
    parser.add_argument("--points", type=parse_points, choices=(4, 6, "all"), default=COMMON.DEFAULT_POINTS,
                        help="生成与四点/六点/全部孔第二阶段一致的宏参数配置")
    parser.add_argument("--mode", choices=("real", "virtual"), default=COMMON.DEFAULT_MODE)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--settings", type=Path, default=None)
    parser.add_argument("--piece", default=default_piece)
    parser.add_argument("--output-dir", type=Path, help="最终 UV 参考输出目录，默认使用本次运行的 captures 目录")
    parser.add_argument("--check", action="store_true", help="仅检查第一阶段配置，不连接设备")
    from loader_app.auto_level.config import add_arguments, resolve_auto_level_options
    add_arguments(parser)
    parser.add_argument("--level-only", action="store_true", help="只调平并辨识 XY，不下降或开启磁吸")
    add_position_preset_arguments(parser)
    add_telemetry_arguments(parser)
    args = parser.parse_args(argv)

    if args.position_preset is None:
        generated_profile, generated_settings = configuration_paths(args.mode, args.points)
    else:
        generated_profile, generated_settings = configuration_paths(
            args.mode, args.points, position_preset=args.position_preset,
        )
    profile = args.profile or generated_profile
    args.settings = args.settings or generated_settings
    run_directory = get_run_directory(args)
    session_path = run_directory / "session.json"

    session = None
    run = None
    outcome, message = "failed", ""
    previous_handler = None
    try:
        session = LoaderSession(
            profile, args.settings, session_path, mode=args.mode, persist_session=False,
            auto_level=resolve_auto_level_options(args),
            piece_name=args.piece,
            log_callback=lambda level, message: print(f"[{level}] {message}"),
        )
        if args.level_only and not args.auto_level:
            raise ValueError("--level-only 需要 --auto-level")
        if args.check:
            for step, *_ in STEPS[:6]:
                session.validate_step(step)
            print("[OK] 第一阶段配置检查通过，未连接设备")
            return 0

        run = start_telemetry(session, args, run_directory=run_directory)
        previous_handler = signal.signal(
            signal.SIGINT,
            lambda *_: session.context.request_cancel(),
        )
        lift_z_mm = real_lift_z_mm if args.mode == "real" else None
        if args.level_only:
            session._run_step("move_pick")
            session._run_step("detect_pick")
            write_json(session_path, session.data)
            print(f"[OK] 调平和 XY 辨识完成，未下降/磁吸；会话：{session_path}")
            outcome = "reported_success"
            return 0
        result_path = run_pick_phase(session, args.output_dir, locked=True, lift_z_mm=lift_z_mm)
        write_json(session_path, session.data)
        print(f"[OK] 第一阶段完成；工件已磁吸并抬升。UV 参考：{result_path}")
        print(f"[OK] 第二阶段取件记录（--session）：{session_path}")
        outcome = "reported_success"
        return 0
    except Exception as exc:
        message = record_error(run,exc)
        print(f"[错误] 第一阶段中止：{exc}")
        return 1
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGINT, previous_handler)
        try:
            if session is not None:
                session.close()
        finally:
            finish_telemetry(run,outcome,message)
