"""第一阶段取件后的原地放回：回到原取件位置与接触高度、关闭磁吸、再回升到取件抬升位。

盖板（phase1_pick_uv.py）与回转工件（rotary_magnet_pick.py）共用本模块，
入口脚本只负责选择参数快照。放回不复用 STEPS 阶段机，避免污染四点/六点
放置流程的检查点；会话中只追加放回记录并把 holding 置为 False。
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import time
from pathlib import Path

from parameters import common as COMMON
from parameters.build import add_position_preset_arguments, default_paths

from loader_app.core.exceptions import ConfigError, ServiceError
from loader_app.core.types import Pose
from loader_app.session import LoaderSession
from loader_app.telemetry import (
    add_telemetry_arguments, finish_telemetry, get_run_directory, record_error, start_telemetry,
)


def open_session(session_path, *, mode=None, points=None, profile=None, settings=None,
                 piece=None, configuration_paths=default_paths, position_preset=None) -> LoaderSession:
    """按会话文件重建同一份配置快照，默认自动识别运行模式与四点/六点。"""
    session_path = Path(session_path).expanduser().resolve()
    if not session_path.is_file():
        raise ConfigError(f"会话文件不存在：{session_path}")
    raw = json.loads(session_path.read_text(encoding="utf-8"))
    mode = mode or raw.get("mode") or COMMON.DEFAULT_MODE
    piece = piece or raw.get("piece") or COMMON.PIECE_NAME
    candidates = [points] if points else [4, 6]
    if profile is not None or settings is not None:
        # 显式覆盖的配置不再尝试推断点数，避免用错快照。
        candidates = candidates[:1]
    error = None
    for candidate in candidates:
        if position_preset is None:
            profile_path, settings_path = configuration_paths(mode, candidate)
        else:
            profile_path, settings_path = configuration_paths(
                mode, candidate, position_preset=position_preset,
            )
        try:
            return LoaderSession(profile or profile_path, settings or settings_path, session_path,
                                 mode=mode, piece_name=piece)
        except ConfigError as exc:
            error = exc
    raise error


def plan_put_back(session: LoaderSession) -> dict:
    """只校验不动作：确认会话处于可放回状态并给出目标位姿。"""
    data = session.data
    if data.get("blocked"):
        raise ServiceError("会话处于中断待核查状态；请先检查现场并恢复会话")
    if data.get("returned"):
        raise ServiceError("本次会话的工件已放回并释放，请使用新的会话文件")
    if data["phase"] not in {"holding_lifted", "above_base", "base_observed", "place_aligned"}:
        raise ServiceError(
            f"放回要求持件且尚未下降放置的会话（holding_lifted/above_base/base_observed/place_aligned），"
            f"当前阶段为 {data['phase']}；请先完整运行对应的第一阶段取件脚本"
        )
    if data.get("holding") is not True:
        raise ServiceError("磁吸持件状态不明确，禁止放回；请人工核查 IO 与工件")
    if data.get("pose") is None:
        raise ServiceError("会话缺少取件抬升位姿，无法回升到初始位置")
    if data.get("pick_aligned_pose") is None:
        raise ServiceError("会话缺少取件对中位姿，无法回到原取件位置")

    contact_z = session.piece.pick_contact_z_mm
    if contact_z is None or not math.isfinite(contact_z):
        raise ConfigError("请先填写实测的取件接触高度 PICK_CONTACT_Z_MM")
    start = Pose.from_sequence(data["pose"])
    aligned = Pose.from_sequence(data["pick_aligned_pose"])
    if contact_z >= start.z:
        raise ServiceError(
            f"取件接触高度 {contact_z:.2f} mm 不低于当前高度 {start.z:.2f} mm，拒绝下降"
        )
    # 若中止在低高度（例如下降放置校验失败），先抬到取件抬升高度再横移，避免贴台面拖行。
    return_z = start.z
    pick_clearance_z = data.get("pick_clearance_z")
    if pick_clearance_z is not None and start.z < float(pick_clearance_z) - COMMON.POSE_XYZ_TOL_MM:
        return_z = float(pick_clearance_z)
    return {
        "start": start,
        "aligned": aligned,
        "return_z": return_z,
        # 在安全高度把 XY 与取件姿态一并恢复到对中位置。
        "level": Pose(aligned.x, aligned.y, return_z, aligned.rx, aligned.ry, aligned.rz),
        "contact_z": float(contact_z),
    }


def release_at_pick(session, robot, *, expected=None):
    piece = session.piece
    pose = robot.get_tcp_pose()
    if expected is not None:
        session.check_pose(pose, expected)
    release_pose = pose.as_list()
    # Preserve an uncertain checkpoint if IO or the release wait is interrupted.
    session.data["holding"] = "uncertain"
    session.save()
    session.context.raise_if_cancelled()
    robot.set_digital_output(piece.magnetic_do, not piece.magnetic_on)
    session.context.wait(0 if session.context.is_virtual else 1.0)
    session.data["holding"] = False
    session.record("magnet_output", channel=piece.magnetic_do, value=not piece.magnetic_on,
                   holding=False, put_back=True, pose=release_pose)
    if piece.payload_empty >= 0:
        robot.set_payload(piece.payload_empty)
    return release_pose


def put_back(session: LoaderSession, *, locked: bool = False) -> dict:
    """执行放回。任何异常都会把会话标记为待核查，与分步流程一致。"""
    if not locked:
        with session.exclusive():
            return put_back(session, locked=True)

    plan = plan_put_back(session)
    data = session.data
    start, level, contact_z = plan["start"], plan["level"], plan["contact_z"]
    return_z = plan["return_z"]

    # movement=True 会先复核当前位姿与会话记录一致，并完成上电使能。
    robot = session.robot("pick", movement=True)
    data["active_step"] = "put_back"
    data["error"] = ""
    session.save()
    started = time.monotonic()
    session.record("putback_started", target_xy=[level.x, level.y], contact_z_mm=contact_z,
                   pose=start.as_list(), update_pose=False)
    session.context.log(f"[放回] 目标位置 X={level.x:.2f} Y={level.y:.2f} Z={contact_z:.2f}")
    try:
        if return_z > start.z + COMMON.POSE_XYZ_TOL_MM:
            session.context.log(
                f"[放回] 当前高度 Z={start.z:.2f} 低于安全回升高度，先垂直抬到 Z={return_z:.2f}"
            )
            session.context.raise_if_cancelled()
            session.move_z(robot, return_z, use_joint_motion=True)
        if math.hypot(level.x - start.x, level.y - start.y) > COMMON.POSE_XYZ_TOL_MM:
            session.context.raise_if_cancelled()
            session.record("motion_started", persist=False, target_pose=level.as_list(),
                           motion_kind="putback_align_xy", update_pose=False)
            robot.move_tcp_joint(level, speed=COMMON.SERVO_SPEED, acc=COMMON.SERVO_ACC, block=True)
            actual = robot.get_tcp_pose()
            session.check_pose(actual, level)
            session.record("motion_completed", persist=False, target_pose=level.as_list(),
                           actual_pose=actual.as_list(), motion_kind="putback_align_xy",
                           update_pose=False)

        session.move_z(robot, contact_z, use_joint_motion=True)

        release_pose = release_at_pick(session, robot)

        session.move_z(robot, return_z, use_joint_motion=True)
        actual = robot.get_tcp_pose()
        # 放回会改变 XY，终点只校验回升高度与工具姿态，不再要求回到起始 XY。
        session.check_pose(actual, Pose(actual.x, actual.y, return_z, level.rx, level.ry, level.rz))
        result = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "contact_z_mm": contact_z,
            "return_z_mm": return_z,
            "release_pose": release_pose,
            "return_pose": actual.as_list(),
            "duration_s": time.monotonic() - started,
        }
        data["put_back"] = result
        data["returned"] = True
        data["active_step"] = None
        session.record("putback_completed", holding=False, pose=actual.as_list(),
                       contact_z_mm=contact_z, duration_s=result["duration_s"])
        session.context.log("[放回] 工件已放回原位置并释放磁吸，已回升到取件抬升位")
        return result
    except BaseException as exc:
        data["blocked"] = True
        data["error"] = str(exc)
        try:
            session.cancel()
        except Exception as stop_error:  # noqa: BLE001 - 停止失败不能掩盖原始异常
            session.context.log(f"停止失败: {stop_error}", level="ERROR")
        try:
            session.record("putback_failed", error=str(exc), holding=data.get("holding"),
                           duration_s=time.monotonic() - started)
        except Exception as save_error:  # noqa: BLE001 - 状态保存失败不掩盖原始异常
            session.context.log(f"异常记录保存失败: {save_error}", level="ERROR")
        raise


def return_without_place(session: LoaderSession) -> dict:
    """放置前下降完成后不释放磁吸：抬回观察高度、搬回取件对中位、
    下降到取件接触高度释放，再抬回取件高度（循环测试用）。
    """
    with session.exclusive():
        return _return_without_place(session)


def _return_without_place(session: LoaderSession) -> dict:
    data = session.data
    if data.get("blocked"):
        raise ServiceError("会话处于中断待核查状态；请先检查现场并恢复会话")
    if data["phase"] != "place_contact":
        raise ServiceError(
            f"不放置搬回要求已下降到放置高度的会话（place_contact），当前阶段为 {data['phase']}"
        )
    if data.get("holding") is not True:
        raise ServiceError("磁吸持件状态不明确，禁止搬回；请人工核查 IO 与工件")
    piece = session.piece
    contact_z = piece.pick_contact_z_mm
    if contact_z is None or not math.isfinite(contact_z):
        raise ConfigError("请先填写实测的取件接触高度 PICK_CONTACT_Z_MM")
    aligned = Pose.from_sequence(data["pick_aligned_pose"])
    place_clearance_z = data.get("place_clearance_z")
    pick_clearance_z = data.get("pick_clearance_z")
    if place_clearance_z is None or pick_clearance_z is None:
        raise ServiceError("会话缺少搬运/取件抬升高度，无法搬回原位置")
    if contact_z >= place_clearance_z:
        raise ServiceError(
            f"取件接触高度 {contact_z:.2f} mm 不低于搬回高度 {place_clearance_z:.2f} mm，拒绝下降"
        )

    robot = session.robot("place", movement=True)
    data["active_step"] = "return_without_place"
    data["error"] = ""
    session.save()
    started = time.monotonic()
    session.record("return_without_place_started", update_pose=False,
                   place_clearance_z_mm=place_clearance_z, pick_contact_z_mm=contact_z,
                   pick_xy=[aligned.x, aligned.y])
    session.context.log(
        f"[不放置搬回] 抬回 Z={place_clearance_z:.2f} → 搬回取件位 X={aligned.x:.2f} "
        f"Y={aligned.y:.2f} → 下降到 Z={contact_z:.2f} 释放 → 抬回 Z={pick_clearance_z:.2f}"
    )
    try:
        session.move_z(robot, place_clearance_z, use_joint_motion=True)

        current = robot.get_tcp_pose()
        level = Pose(aligned.x, aligned.y, current.z, aligned.rx, aligned.ry, aligned.rz)
        session.context.raise_if_cancelled()
        motion_started = time.monotonic()
        session.record("motion_started", persist=False, target_pose=level.as_list(),
                       motion_kind="return_to_pick_xy", update_pose=False)
        robot.move_tcp_joint(level, speed=COMMON.SERVO_SPEED, acc=COMMON.SERVO_ACC, block=True)
        actual = robot.get_tcp_pose()
        session.check_pose(actual, level)
        session.record("motion_completed", persist=False, target_pose=level.as_list(),
                       actual_pose=actual.as_list(), duration_s=time.monotonic() - motion_started,
                       motion_kind="return_to_pick_xy", update_pose=False)
        session.context.wait(0 if session.context.is_virtual else COMMON.PATH_SETTLE_S)

        session.move_z(robot, contact_z, use_joint_motion=True)

        # 先记录不明确，再下发 IO；中途失败时不会伪装成已释放。
        data["holding"] = "uncertain"
        session.save()
        session.context.raise_if_cancelled()
        robot.set_digital_output(piece.magnetic_do, not piece.magnetic_on)
        session.context.wait(1.0)
        data["holding"] = False
        session.save()
        session.record("magnet_output", channel=piece.magnetic_do, value=not piece.magnetic_on,
                       holding=False, return_without_place=True)
        if piece.payload_empty >= 0:
            robot.set_payload(piece.payload_empty)

        session.move_z(robot, pick_clearance_z, use_joint_motion=True)
        actual = robot.get_tcp_pose()
        session.check_pose(actual, Pose(actual.x, actual.y, pick_clearance_z,
                                        aligned.rx, aligned.ry, aligned.rz))
        result = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "aligned_pose": data.get("place_aligned_pose"),
            "place_clearance_z_mm": float(place_clearance_z),
            "pick_contact_z_mm": float(contact_z),
            "pick_clearance_z_mm": float(pick_clearance_z),
            "release_pose": [actual.x, actual.y, contact_z, actual.rx, actual.ry, actual.rz],
            "return_pose": actual.as_list(),
            "duration_s": time.monotonic() - started,
        }
        data["return_without_place"] = result
        data["returned"] = True
        data["placed"] = False
        data["phase"] = "complete"
        data["active_step"] = None
        session.record("return_without_place_completed", holding=False, pose=actual.as_list(),
                       duration_s=result["duration_s"])
        session.context.log("[不放置搬回] 工件已在取件原位释放并抬回取件高度")
        return result
    except BaseException as exc:
        data["blocked"] = True
        data["error"] = str(exc)
        try:
            session.cancel()
        except Exception as stop_error:  # noqa: BLE001 - 停止失败不能掩盖原始异常
            session.context.log(f"停止失败: {stop_error}", level="ERROR")
        try:
            session.record("return_without_place_failed", error=str(exc), holding=data.get("holding"),
                           duration_s=time.monotonic() - started)
        except Exception as save_error:  # noqa: BLE001 - 状态保存失败不掩盖原始异常
            session.context.log(f"异常记录保存失败: {save_error}", level="ERROR")
        raise


def main(argv=None, *, configuration_paths=default_paths) -> int:
    parser = argparse.ArgumentParser(description="第一阶段取件后原地放回：原位置原高度释放磁吸并回升")
    parser.add_argument("--session", type=Path, required=True, help="第一阶段输出的 session.json")
    parser.add_argument("--mode", choices=("real", "virtual"), default=None, help="默认读取会话文件")
    parser.add_argument("--points", type=int, choices=(4, 6), default=None, help="默认按会话指纹自动识别")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--piece", default=None, help="默认读取会话文件")
    parser.add_argument("--check", action="store_true", help="仅校验会话状态与配置，不连接设备")
    add_position_preset_arguments(parser)
    add_telemetry_arguments(parser)
    args = parser.parse_args(argv)

    session = None
    run = None
    outcome, message = "failed", ""
    previous_handler = None
    try:
        session = open_session(args.session, mode=args.mode, points=args.points, profile=args.profile,
                               settings=args.settings, piece=args.piece,
                               configuration_paths=configuration_paths,
                               position_preset=args.position_preset)
        plan = plan_put_back(session)
        if args.check:
            print(f"[OK] 放回配置检查通过：X={plan['level'].x:.2f} Y={plan['level'].y:.2f} "
                  f"Z={plan['contact_z']:.2f} → 回升 Z={plan['start'].z:.2f}，未连接设备")
            return 0

        run = start_telemetry(session, args, run_directory=get_run_directory(args))
        previous_handler = signal.signal(signal.SIGINT, lambda *_: session.context.request_cancel())
        result = put_back(session)
        print(f"[OK] 工件已放回并释放磁吸；回升位姿：{result['return_pose']}")
        outcome = "reported_success"
        return 0
    except Exception as exc:
        message = record_error(run, exc)
        print(f"[错误] 放回中止：{exc}")
        return 1
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGINT, previous_handler)
        try:
            if session is not None:
                session.close()
        finally:
            finish_telemetry(run, outcome, message)
