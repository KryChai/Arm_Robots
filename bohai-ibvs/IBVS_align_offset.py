# IBVS_align_offset.py
# 一条龙流程：先视觉伺服把孔对到画面中心，对准后再从那个位置偏移一段距离
if __name__ == "__main__":
    from run_logging import enable_run_logging

    enable_run_logging(__file__)

import numpy as np
import requests
import time
import sys
import os
import cv2
from camera_config import CAM_WIDTH, CAM_HEIGHT, CALIBRATION_STATUS, open_camera, validate_frame
import math
import argparse
from dataclasses import replace
from functools import wraps
from datetime import datetime
from ctypes import *
from uuid import uuid4
from pathlib import Path

import cgxiapi
import basestruct
from servo_control import ServoSettings, ServoStep, ServoStepController
from experiment_recording import (archive_observation, capture_details, current_recording,
                                  record_measurement, record_request, timed_operation, write_image)
from yolo_service_api import (
    DEFAULT_DETECTION_URL, YoloProtocolError as DetectionAPIError, YoloRequestError,
    parse_hole_center, post_image, post_image_file, read_yolo_response, usb_hole_endpoint,
)
from circle_center_servo import (
    CircleMeasurementError, CircleRefinementClient, CircleServoSettings, fine_log_summary,
    refinement_url, run_fine_alignment,
)

# ======================== photo 目录 ========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PHOTO_DIR = os.path.join(BASE_DIR, "photo")
if not os.path.exists(PHOTO_DIR):
    os.makedirs(PHOTO_DIR)

# ======================== USB摄像头 ========================
cap = None
last_saved_path = ""
_last_capture = None

def init_camera(cam_index=0):
    global cap, _continuous_camera, _continuous_ack
    try:
        cap = open_camera(cam_index, CAM_WIDTH, CAM_HEIGHT)
    except RuntimeError as error:
        cap = None
        print(error)
        return False
    _continuous_camera, _continuous_ack = None, None
    if AUTOFOCUS_CONTINUOUS:
        _continuous_ack = bool(cap.set(cv2.CAP_PROP_AUTOFOCUS, 1))
        _continuous_camera = cap
        print(f"[对焦] 全程连续自动对焦已请求开启，backend_ack={_continuous_ack}")
    print(f"[USB相机] 初始化成功，分辨率 {CAM_WIDTH} × {CAM_HEIGHT}")
    return True

# ======================== 关键节点对焦 ========================
# 全程开启 AF；关键节点只等待画面稳定，不关闭 AF 或反复重启扫描。
AUTOFOCUS_CONTINUOUS = True
_continuous_camera = None
_continuous_ack = None
AUTOFOCUS_BEFORE_CAPTURE = False
AUTOFOCUS_TIMEOUT_S = 4.0
AUTOFOCUS_MIN_WAIT_S = 1.5
AUTOFOCUS_STABLE_FRAMES = 3
AUTOFOCUS_STABLE_RATIO = 0.05
AUTOFOCUS_MIN_INTERVAL_S = 5.0
_focus_camera = None
_focus_at = None
_focus_result = None


def frame_sharpness(frame):
    from camera_autofocus import sharpness
    return sharpness(frame)


def trigger_autofocus(camera=None, *, force=False, required=False):
    """Focus is best effort; required only enforces camera availability, not sharpness."""
    global _focus_camera, _focus_at, _focus_result
    camera = cap if camera is None else camera
    if camera is None or not camera.isOpened():
        if required:
            raise RuntimeError("关键节点对焦失败：相机未打开")
        return None
    if (not AUTOFOCUS_CONTINUOUS and not force and camera is _focus_camera and _focus_at is not None
            and time.monotonic() - _focus_at < AUTOFOCUS_MIN_INTERVAL_S):
        return _focus_result
    _focus_camera, _focus_at, _focus_result = None, None, None
    settings = dict(timeout_s=AUTOFOCUS_TIMEOUT_S, min_wait_s=AUTOFOCUS_MIN_WAIT_S,
                    stable_frames=AUTOFOCUS_STABLE_FRAMES, stable_ratio=AUTOFOCUS_STABLE_RATIO,
                    continuous=AUTOFOCUS_CONTINUOUS)
    try:
        # Shared preview owns its VideoCapture; never reopen or use it from this thread.
        if callable(getattr(type(camera), "autofocus", None)):
            result = camera.autofocus(settings)
        else:
            from camera_autofocus import focus_capture
            if camera is _continuous_camera:
                settings["enabled_ack"] = _continuous_ack
            result = focus_capture(camera, settings)
    except (AttributeError, TypeError, ValueError, RuntimeError, TimeoutError, cv2.error) as error:
        result = dict(status="failed", reason=str(error), score=None)
    print(f"[对焦] status={result['status']} score={result.get('score')} "
          f"mode={result.get('mode')} enable_ack={result.get('enable_ack')} "
          f"baseline={result.get('baseline')} peak={result.get('peak')} elapsed_s={result.get('elapsed_s')} "
          f"reason={result.get('reason', '')}")
    context = current_recording()
    if context is not None:
        context.record("autofocus_result", settings=settings, result=result)
    if result["status"] == "failed":
        print("[对焦] 本次对焦未确认稳定，忽略对焦失败并继续拍照和视觉检测")
        return None
    if result["status"] == "unsupported":
        print("[对焦] 后端未确认自动对焦；仅验证了当前画面稳定，未确认镜头重新对焦")
    elif not AUTOFOCUS_CONTINUOUS:
        _focus_camera, _focus_at, _focus_result = camera, time.monotonic(), result
    return result


def capture_one_image(prefix="IMG", autofocus=None):
    # 拍一张存到 photo 目录，文件名带 prefix 好区分是哪个阶段拍的
    # autofocus=True 是给关键节点用的，一般拍照走默认开关
    global last_saved_path, _last_capture
    context = current_recording()
    last_saved_path = ""
    _last_capture = None
    if cap is None or not cap.isOpened():
        if context is not None:
            context.record("capture_failed", role=prefix, reason="camera_unavailable")
        print("相机未打开")
        return None

    # 关键节点在机械臂停稳后等待新帧清晰度稳定；连续模式不重设 AF 属性。
    need_focus = AUTOFOCUS_BEFORE_CAPTURE if autofocus is None else autofocus
    if need_focus:
        trigger_autofocus(force=True, required=True)

    # 丢掉缓存里的旧帧再取
    read_ms = 0.0
    for index in range(3):
        started = time.perf_counter()
        ret, frame = cap.read()
        read_ms += (time.perf_counter() - started) * 1000
        if ret and frame is not None and index < 2:
            archive_observation(frame, f"{prefix}_buffer")
    if not ret:
        if context is not None:
            context.record("capture_failed", role=prefix, reason="frame_unavailable")
        print("读取画面失败")
        return None

    validate_frame(frame, CAM_WIDTH, CAM_HEIGHT)

    # 同一秒内可能多次检测/重试，加入微秒避免覆盖上一张照片。
    strTime = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{prefix}_{strTime}.jpg"
    save_path = os.path.join(PHOTO_DIR, filename)
    if context is not None:
        try:
            path = context.store_frame(frame, save_path, role=prefix, read_ms=read_ms)
        except (OSError, cv2.error) as error:
            context.record("capture_failed", role=prefix, reason=str(error))
            print(f"[实验] 图像编码失败: {error}")
            return None
        last_saved_path = path if context.reference(path) else ""
        return path
    if not cv2.imwrite(save_path, frame):
        print(f"图片保存失败: {save_path}")
        return None
    last_saved_path = os.path.abspath(save_path)
    _last_capture = (last_saved_path, frame)
    print(f"✅ 图片已保存: {last_saved_path}")
    return last_saved_path


def read_captured_image(path):
    """Reuse the camera frame for display and size checks on the control thread."""
    context = current_recording()
    frame = context.matching_frame(path) if context is not None else None
    if frame is not None:
        return frame[1]
    capture = _last_capture
    if capture is not None and os.path.abspath(path) == capture[0]:
        return capture[1]
    return cv2.imread(os.fspath(path))

# ======================== 机械臂控制（沿用 USB_IBVS_Core 的逻辑） ========================
class RobotController:
    telemetry = None

    def _record(self, event, **values):
        if self.telemetry is not None:
            try:
                self.telemetry.record(event, **values)
            except Exception as error:
                print(f"[可视化] 记录失败，控制流程继续: {error}")

    def _phase(self, phase):
        if self.telemetry is not None:
            try:
                self.telemetry.set_phase(phase)
            except Exception as error:
                print(f"[可视化] 阶段记录失败，控制流程继续: {error}")

    def _sample_feedback(self):
        if self.telemetry is None:
            return
        try:
            state = basestruct.RobotStateData()
            result = cgxiapi.cr_get_robotStateData(self.robotHandle, byref(state))
            if result.value != basestruct.CRresult.sucess:
                raise RuntimeError(f"读取反馈失败: {result.value}")
            self._record("feedback", tcp=list(state.tcpActualPose),
                         joints=list(state.jointActualPos))
        except Exception as error:
            self._record("feedback_failed", message=str(error))

    @staticmethod
    def _check_sdk(result, action):
        code = getattr(result, "value", result)
        if code != basestruct.CRresult.sucess:
            raise RuntimeError(f"{action}失败，错误码: {code}")

    def __init__(self, ip=None, port=2323, password=None):
        self.robotHandle = 1
        ip = ip or os.environ["IBVS_ROBOT_IP"]
        password = password or os.environ["IBVS_ROBOT_PASSWORD"]
        re1 = cgxiapi.cr_create_robot(self.robotHandle, ip, port, password)
        if re1[0].value != 0:
            raise Exception(f"机械臂连接失败，返回值: {re1[0].value}")
        self.robotHandle = re1[1].value
        self.is_connected = True
        print(f"[连接] 机械臂连接成功，句柄: {self.robotHandle}")

    def get_tcp_offset(self):
        tcpMsg = basestruct.TCPMsg()
        py_tcpMsg_pointer_ = byref(tcpMsg)
        result = cgxiapi.cr_get_currentTCPmsg(self.robotHandle, py_tcpMsg_pointer_)
        self._check_sdk(result, "读取 TCP 偏移")
        offset = list(tcpMsg.tcpOffset)
        return offset

    def get_current_joints(self):
        jointpose = [0.0] * 6
        result = cgxiapi.cr_get_jointActualPos(self.robotHandle, jointpose)
        self._check_sdk(result, "读取实际关节")
        return jointpose

    def get_current_tcp_pose(self):
        pose = [0.0] * 6
        result = cgxiapi.cr_get_tcpActualPose(self.robotHandle, pose)
        self._check_sdk(result, "读取实际 TCP")
        return pose

    def tcp_pose_to_flange_pose(self, tcp_pose, tcp_offset):
        flange_pose = [0.0] * 6
        result = cgxiapi.cr_TcpToFlangePose(tcp_pose, tcp_offset, flange_pose)
        self._check_sdk(result, "TCP 转法兰")
        return flange_pose

    def inverse_kinematics_by_flange_pose(self, target_flange_pose, reference_joints=None):
        if reference_joints is None:
            reference_joints = self.get_current_joints()

        target_jointpose = [0.0] * 6
        result = cgxiapi.cr_kineInverse(
            self.robotHandle,
            target_flange_pose,
            reference_joints,
            target_jointpose
        )
        if result.value != 0:
            raise Exception(f"逆运动学求解失败，返回值: {result.value} (可能目标点位不可达)")
        return target_jointpose

    def fault_reset(self):
        result = cgxiapi.cr_FaultReset(self.robotHandle)
        if result.value == 0:
            print("[成功] 故障复位成功")
        else:
            print(f"[错误] 故障复位失败，错误码: {result.value}")

    def power_on(self):
        result = cgxiapi.cr_poweron(self.robotHandle)
        if result.value == 0:
            print("[成功] 上电成功")
        else:
            print(f"[错误] 上电失败，错误码: {result.value}")

    def enable(self):
        result = cgxiapi.cr_enable(self.robotHandle)
        if result.value == 0:
            print("[成功] 使能成功")
        else:
            print(f"[错误] 使能失败，错误码: {result.value}")

    @timed_operation("sdk_motion", command="joint")
    def move_to_joint(self, joint_angles, speed=30, acc=30):
        self._record("joint_target", target_joints=joint_angles)
        pointControlPara = basestruct.PointControlPara()
        pointControlPara.jointpos = tuple(joint_angles)
        pointControlPara.pose = (0, 0, 0, 0, 0, 0)
        pointControlPara.tcpOffset = (0, 0, 0, 0, 0, 0)
        pointControlPara.tcpID = -1
        pointControlPara.speed = (speed, speed, speed, speed, speed, speed)
        pointControlPara.acc = (acc, acc, acc, acc, acc, acc)
        pointControlPara.coordinatePose = (0, 0, 0, 0, 0, 0)
        pointControlPara.jerk = (0, 0, 0, 0, 0, 0)
        pointControlPara.coordinateType = basestruct.CoordinateType.jointCoordinate
        pointControlPara.pointTransType = basestruct.PointTransType.pointTransStop
        pointControlPara.pointTransRadius = 0
        pointControlPara.poseTranType = basestruct.PoseTranType.poseTranMoveToTargetPose
        pointControlPara.motiontriggerMode = basestruct.MotiontriggerMode.MovetriggerbyOnlyRpc
        res = cgxiapi.cr_move_joint(self.robotHandle, pointControlPara, 1)
        if res.value == basestruct.CRresult.sucess:
            print(f"[运动] 关节运动执行成功")
            self._sample_feedback()
        else:
            raise RuntimeError(f"关节运动启动失败: {res.value}")

    @timed_operation("arrival_wait")
    def wait_arrive(self):
        # 轮询关节角，连续读几次基本不动了才算到位
        time.sleep(0.5)
        prev = self.get_current_joints()
        stable_count = 0
        for _ in range(100):
            time.sleep(0.05)
            curr = self.get_current_joints()
            diff = sum(abs(a - b) for a, b in zip(prev, curr))
            if diff < 0.01:
                stable_count += 1
                if stable_count >= 6:
                    return
            else:
                stable_count = 0
            prev = curr
        raise TimeoutError("机械臂等待停稳超时")

    def close(self):
        cgxiapi.cr_destroy_robot(self.robotHandle)
        print("\n[连接] 机械臂连接已断开")

# ======================== 视觉伺服配置（装配入口共用） ========================
YOLO_API_URL = DEFAULT_DETECTION_URL
CONF_THRESH = 0.5
# Old-camera J values require recalibration for this new 4K lens.
cx = CAM_WIDTH / 2   # u
cy = CAM_HEIGHT / 2  # v

# 第二阶段框中心对准与第三阶段圆心精调共用下方 FINE_J，单位 px/mm。

ALIGN_TOL_PX = 10.0  # 第二阶段交接阈值；第三阶段仍由 FINE_ALIGN_TOL_PX 独立验收
SERVO_GAIN = 0.30    # 第二阶段基础增益；fixed 模式每轮固定使用
SERVO_MODE = "adaptive"  # adaptive：变增益/步长；fixed：固定增益对照
ADAPTIVE_MAX_GAIN = 0.50
ADAPTIVE_TRANSITION_ERROR_PX = 40.0
ADAPTIVE_SLOWDOWN_ERROR_PX = 20.0
ADAPTIVE_NEAR_STEP_RATIO = 0.2
ADAPTIVE_MIN_GAIN_SCALE = 0.5  # 避免退让到无法有效执行的微小指令
ADAPTIVE_INCREASE_TOLERANCE = 0.10  # 对框中心测量抖动更宽容
ADAPTIVE_RECOVERY_FACTOR = 1.2


def create_servo_controller(max_step_mm=None, mode=None, *, gain=None, max_gain=None):
    return ServoStepController(J, ServoSettings(
        mode=SERVO_MODE if mode is None else mode,
        gain=SERVO_GAIN if gain is None else gain,
        max_gain=ADAPTIVE_MAX_GAIN if max_gain is None else max_gain,
        align_tol_px=ALIGN_TOL_PX, transition_error_px=ADAPTIVE_TRANSITION_ERROR_PX,
        slowdown_error_px=ADAPTIVE_SLOWDOWN_ERROR_PX,
        max_step_mm=COARSE_MAX_STEP_MM if max_step_mm is None else max_step_mm,
        near_step_ratio=ADAPTIVE_NEAR_STEP_RATIO,
        min_gain_scale=ADAPTIVE_MIN_GAIN_SCALE,
        increase_tolerance=ADAPTIVE_INCREASE_TOLERANCE,
        recovery_factor=ADAPTIVE_RECOVERY_FACTOR,
    ))


def configure_servo(mode=None, max_step_mm=None, *, gain=None, max_gain=None):
    """Apply CLI mode and validate all settings before connecting to hardware."""
    global SERVO_MODE
    settings = create_servo_controller(max_step_mm, mode, gain=gain, max_gain=max_gain).settings
    if mode is not None:
        SERVO_MODE = settings.mode
    from dataclasses import asdict
    return {"servo_mode": settings.mode, "gain": settings.gain,
            "step_control": asdict(settings),
            "fine_enabled": FINE_ENABLED, "fine_jacobian_px_per_mm": FINE_J.tolist(),
            "fine_settings": asdict(FINE_SETTINGS), "fine_settle_s": FINE_SETTLE_S,
            "fine_align_tol_px": FINE_SETTINGS.tolerance_px}

# 此分支从 dev/master 接入新的逐孔外圈圆接口，不依赖旧粗精/在线 J 分支。
FINE_ENABLED = True
# 低位共享局部雅可比（px/mm）：2026-11-03 16:24 日志的 13 组实际 XY 位移。
# 鲁棒正则拟合，以旧 J 为先验；运动方向单一，尚非独立二维标定。
# 复算工具/适用限制见 docs/LOW_VIEW_TUNING.md；第一阶段 COARSE_J 独立保留。
FINE_J = np.array([
    [-19.12, 0.80],
    [0.17, 22.51],
])
J = FINE_J  # 框中心对准与圆心精调共用同一矩阵
FINE_ALIGN_TOL_PX = 4.0  # 低位圆心精调的原图像素误差阈值
FINE_Z_TOLERANCE_MM = 1.0  # 精调相对起始高度及运动到位的独立 Z 容差
FINE_SETTLE_S = 0.5  # 精调每次采图前的停稳等待（秒），装配与独立入口共用
FINE_SETTINGS = CircleServoSettings(
    tolerance_px=FINE_ALIGN_TOL_PX,
    z_tolerance_mm=FINE_Z_TOLERANCE_MM,
    gain=0.45,          # 接近验收阈值时的增益
    max_gain=0.70,
    full_gain_error_px=10.0,  # 从精调验收阈值到 10 px 线性提高增益
    max_step_mm=0.50,   # 精调单步 XY 位移范数上限（mm）
    stable_frames=3,    # 连续达标帧数
    stability_px=2.0,   # 达标帧圆心相对均值的最大散布（px）
)
CIRCLE_REFINE_URL = None  # None 时从 usb_hole7/11_detect 自动选择同型号路由
COARSE_MAX_ITERATIONS = 100
COARSE_MAX_FAILURES = 3
COARSE_MAX_STEP_MM = 1.0
VISUALIZATION_ENABLED = True
CIRCLE_PLOTS_ENABLED = True
_alignment_run = None


def record_alignment(event, **data):
    if _alignment_run is not None:
        try:
            _alignment_run(event, **data)
        except (OSError, TypeError, ValueError) as error:
            context = current_recording()
            if context is not None:
                context.record("circle_recording_failed", circle_event=event, reason=str(error))
            print(f"[CircleData] 对准事件保存失败: {error}")


def visualize_alignment(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        global _alignment_run
        if not VISUALIZATION_ENABLED or _alignment_run is not None:
            return function(*args, **kwargs)
        from circle_visualization import CircleRun
        context = current_recording()
        if context is not None and context.telemetry is None:
            return function(*args, **kwargs)
        try:
            run = (CircleRun(context.directory / "circle", artifact_root=context.directory)
                   if context is not None else CircleRun(os.path.join(BASE_DIR, "logs", "circle")))
        except OSError as error:
            if context is not None:
                context.record("circle_recording_failed", reason=str(error))
            print(f"[CircleData] 无法创建对准日志: {error}")
            return function(*args, **kwargs)
        _alignment_run = run
        try:
            record_alignment("alignment_start", jacobian=np.asarray(J).tolist(),
                fine_jacobian=np.asarray(FINE_J).tolist(), fine_settle_s=FINE_SETTLE_S, target_uv=[cx, cy],
                fine_enabled=FINE_ENABLED, coarse_gain=SERVO_GAIN, coarse_tolerance_px=ALIGN_TOL_PX,
                **({"image_mode": context.image_mode} if context is not None else {}))
            result = function(*args, **kwargs)
            record_alignment("alignment_complete", tcp=result)
            return result
        except BaseException as error:
            record_alignment("alignment_failed", reason=str(error), exception=type(error).__name__)
            raise
        finally:
            _alignment_run = None
            run.finish(plots=CIRCLE_PLOTS_ENABLED and (context is None or context.save_plots), background=True)
    return wrapped


def configure_alignment(argv=None, *, parser=None):
    """Parse before opening camera/robot; coarse-only is an explicit baseline."""
    global FINE_ENABLED, CIRCLE_REFINE_URL, CIRCLE_PLOTS_ENABLED, FINE_SETTINGS, YOLO_API_URL
    register_only = parser is not None
    parser = parser or argparse.ArgumentParser(description="YOLO 粗对准 + 外圈圆心精调 + 装配偏移")
    parser.add_argument("--alignment-mode", choices=("coarse-fine", "coarse-only"), default="coarse-fine")
    parser.add_argument("--yolo-api-url", help="yolo_service 的 7 型或 11 型 detect 完整 URL")
    parser.add_argument("--circle-refine-url", help="同型号 circle_refine 接口的完整 URL")
    parser.add_argument("--no-circle-plots", action="store_true", help="只记录数据，结束后不自动绘图")
    parser.add_argument("--allow-smoothing-sensitive", action="store_true",
                        help="启用平滑敏感性受限容错（默认关闭，需三帧稳定确认）")
    parser.add_argument("--smoothing-max-shift-px", type=float, default=2.0,
                        help="容错允许的尺度圆心偏移上限，范围 (1, 2] px，默认 2")
    if register_only:
        return parser
    args = argv if isinstance(argv, argparse.Namespace) else parser.parse_args(argv)
    try:
        detection_url = usb_hole_endpoint(getattr(args, "yolo_api_url", None) or YOLO_API_URL, "detect")
        if args.alignment_mode == "coarse-fine":
            refinement_url(detection_url, args.circle_refine_url)
    except ValueError as error:
        parser.error(str(error))
    YOLO_API_URL = detection_url
    FINE_ENABLED = args.alignment_mode == "coarse-fine"
    CIRCLE_REFINE_URL = args.circle_refine_url
    CIRCLE_PLOTS_ENABLED = not args.no_circle_plots
    FINE_SETTINGS = replace(FINE_SETTINGS,
                           allow_smoothing_sensitive=args.allow_smoothing_sensitive,
                           smoothing_max_shift_px=args.smoothing_max_shift_px)
    if FINE_ENABLED:
        try:
            FINE_SETTINGS.validate()
        except ValueError as error:
            parser.error(str(error))
        fine_jacobian = np.asarray(FINE_J, dtype=float)
        if (fine_jacobian.shape != (2, 2) or not np.isfinite(fine_jacobian).all()
                or np.linalg.cond(fine_jacobian) > 1e6):
            parser.error("FINE_J 必须是非奇异、有限的 2×2 精调雅可比矩阵")
        if not np.isfinite(FINE_SETTLE_S) or FINE_SETTLE_S < 0:
            parser.error("FINE_SETTLE_S 必须是有限非负数")
    return args


def fine_align(robot, tcp_offset, seed_hole, move=None, *, tracking=None):
    """Shared second stage for standalone alignment and complete assembly."""
    owner = vars(robot).get("task", robot)
    owner._phase("circle_fine")
    coarse_iterations = vars(owner).get("_vision_iteration", 0)
    settle_until = 0.0
    current_frame = None
    # AF 全程开启；进入精调前已有同高度稳定检查，逐帧仍须通过圆拟合质量/稳定性检查。

    def record(event, **data):
        nonlocal settle_until
        if event in ("fine_start", "fine_motion_complete"):
            settle_until = time.monotonic() + FINE_SETTLE_S
        summary = fine_log_summary(event, **data)
        if summary:
            print("[CircleFine] " + summary)
        record_alignment(event, **data)
        context = current_recording()
        if context is not None and event in ("fine_rejected", "fine_aligned", "fine_start", "fine_motion_complete"):
            context.record(event, **data)
        iteration = coarse_iterations + data.get("iteration", 0)
        if event == "fine_measurement":
            u, v = data["center"]
            record_measurement(current_frame, data.get("iteration"), "outer_rim_center", accepted=True)
            owner._record("vision", iteration=iteration, stage_iteration=data.get("iteration"), u_px=u, v_px=v,
                          error_u_px=u-cx, error_v_px=v-cy,
                          error_norm_px=data["error_px"], confidence=data.get("confidence"))
        elif event == "fine_rejected":
            record_measurement(current_frame, data.get("iteration"), "outer_rim_center", accepted=False)
            owner._record("detection_failed", iteration=iteration, stage_iteration=data.get("iteration"), message=data["reason"])
        elif event == "fine_control":
            requested = np.asarray(data["requested_xy"])
            selected = np.asarray(data["delta_xy"])
            step = ServoStep(
                requested, selected, data["gain"], data["gain"],
                1.0, FINE_SETTINGS.max_step_mm, False)
            owner._record("control", iteration=iteration, stage_iteration=data.get("iteration"),
                          target_tcp=data["target_tcp"], **step.telemetry())
            owner._record("tcp_target", target_tcp=data["target_tcp"])
        elif event == "fine_motion_complete":
            owner._sample_feedback()
        elif event == "fine_aligned":
            owner._record("fine_aligned", iteration=iteration, stage_iteration=data.get("iteration"), tcp=data["tcp"])
        if event == "circle_response" and hasattr(cap, "update_circle"):
            payload = data["response"]
            cap.update_circle(payload.get("data") if isinstance(payload, dict) else None)

    url = tracking.refine_url if tracking is not None else refinement_url(YOLO_API_URL, CIRCLE_REFINE_URL)
    client = CircleRefinementClient(url,
                                    (CAM_WIDTH, CAM_HEIGHT), CONF_THRESH, FINE_SETTINGS, record=record,
                                    read_image=read_captured_image)

    def measure(hint):
        nonlocal current_frame
        if hasattr(cap, "update_circle"):
            cap.update_circle(None)
        # Stationary confirmation and retry frames share the same settle deadline.
        remaining = settle_until - time.monotonic()
        if remaining > 0:
            with timed_operation("settle", requested_s=remaining):
                time.sleep(remaining)
        image_path = capture_one_image(prefix="FINE")
        current_frame = image_path
        if not image_path:
            return None
        # circle_refine includes detection and returns its detection_center.
        capture = capture_details(image_path)
        record("fine_capture", image=capture["image_path"], capture_id=capture["capture_id"],
               expected_detection=hint.tolist())
        return client.measure(image_path, hint)

    def move_checked(destination):
        flange = robot.tcp_pose_to_flange_pose(destination, tcp_offset)
        joints = robot.inverse_kinematics_by_flange_pose(flange, robot.get_current_joints())
        robot.move_to_joint(joints, speed=20, acc=20)
        robot.wait_arrive()
        # Shared fine-stage polling checks XY/Z/orientation with their own
        # tolerances; avoid an earlier hard-coded 3D 0.1 mm rejection here.

    print("\n===== 视觉阶段2：螺孔外圈圆心精调 =====")
    return run_fine_alignment(seed_hole[:2], measure=measure, get_pose=robot.get_current_tcp_pose,
                              move=move or move_checked, jacobian=FINE_J, target_uv=(cx, cy),
                              settings=FINE_SETTINGS, record=record)

# ======================== 对准后的偏移量（基坐标系，mm） ========================
# 想让末端在对准点基础上挪到哪，就填多少，姿态不变。默认全 0 等于原地不动
OFFSET_X = -22.76 # -32.29 # -25.48 不要改我这里的注释
OFFSET_Y = 85.57 # 85 # 84.24 不要改我注释
# OFFSET_X = 0.0
# OFFSET_Y = 0.0
OFFSET_Z = 0.0

# ======================== 拍图+检测，返回置信度最高的那个孔 ========================
def _publish_detection_preview(hole=None, bbox=None, image_size=None, holes=None, *, tracking=None):
    """仅向共享预览发布结果；独立 VideoCapture 不需要此显示接口。"""
    update = getattr(cap, "update_detection", None)
    if callable(update):
        if tracking is None:
            update(hole, bbox, image_size, holes)
        else:
            update(hole, bbox, image_size, holes, tracking=tracking)


def parse_detection_bbox(hole_info):
    """边框是可选显示数据；兼容旧服务，坏框不影响有效孔心控制。"""
    keys = ("x1", "y1", "x2", "y2")
    if not any(key in hole_info for key in keys):
        return None
    try:
        bbox = tuple(float(hole_info[key]) for key in keys)
        if not np.all(np.isfinite(bbox)) or bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
            raise ValueError("边框坐标无效")
        return bbox
    except (KeyError, TypeError, ValueError, OverflowError):
        print("[IBVS] 检测框缺失或无效，仅显示孔心")
        return None


def draw_detection_box(frame, bbox, image_size=None):
    """把原始像素边框缩放并裁剪到显示画面；不更改原始检测坐标。"""
    if bbox is None:
        return
    height, width = frame.shape[:2]
    source_width, source_height = image_size or (width, height)
    x1, y1, x2, y2 = bbox
    x1, x2 = x1 * width / source_width, x2 * width / source_width
    y1, y2 = y1 * height / source_height, y2 * height / source_height
    if x2 < 0 or y2 < 0 or x1 >= width or y1 >= height:
        return
    left, right = (int(round(np.clip(x, 0, width - 1))) for x in (x1, x2))
    top, bottom = (int(round(np.clip(y, 0, height - 1))) for y in (y1, y2))
    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2, cv2.LINE_AA)


def _parse_detection_hole(info):
    return parse_hole_center(info), parse_detection_bbox(info)


def parse_detection_holes(data):
    """读取全孔列表或旧版单孔结果；保留返回顺序供本帧显示编号。"""
    if not isinstance(data, dict):
        raise DetectionAPIError("YOLO响应缺少 data.max_conf_hole 或 data.all_holes")
    if "all_holes" in data:
        raw_holes = data["all_holes"]
        if not isinstance(raw_holes, list):
            raise DetectionAPIError("YOLO响应 data.all_holes 应为数组")
    elif "max_conf_hole" in data:
        raw_holes = [] if data["max_conf_hole"] is None else [data["max_conf_hole"]]
    else:
        raise DetectionAPIError("YOLO响应缺少 data.max_conf_hole 或 data.all_holes")
    return tuple(_parse_detection_hole(info) for info in raw_holes)


def draw_detection_holes(frame, holes, image_size=None, *, target_id=None):
    """绘制原图像素距离，追踪结果使用服务端孔位 ID。"""
    height, width = frame.shape[:2]
    source_width, source_height = image_size or (width, height)
    center = (width // 2, height // 2)
    labelled_holes = holes.items() if isinstance(holes, dict) else enumerate(holes, 1)
    for index, (hole, bbox) in labelled_holes:
        draw_detection_box(frame, bbox, (source_width, source_height))
        u, v, _ = hole
        if not (0 <= u < source_width and 0 <= v < source_height):
            continue
        point = (min(round(u * width / source_width), width - 1),
                 min(round(v * height / source_height), height - 1))
        distance = float(np.hypot(u - source_width / 2.0, v - source_height / 2.0))
        target = index == target_id
        color = (0, 165, 255) if target else (0, 255, 255)
        cv2.line(frame, center, point, color, 3 if target else 2, cv2.LINE_AA)
        cv2.drawMarker(frame, point, color if target else (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
        if target:
            cv2.circle(frame, point, 17, color, 2, cv2.LINE_AA)
        label = f"#{index} {'TARGET ' if target else ''}{distance:.1f} px"
        font_scale = max(0.5, min(width / 1600.0, 0.85))
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        position = (max(0, min(point[0] + 10, width - text_width - 2)),
                    max(text_height + 2, min(point[1] - 12, height - baseline - 2)))
        cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, 1, cv2.LINE_AA)


def tracking_overlay_label(tracking):
    target_id = tracking["target_hole_id"]
    state = tracking["tracking_status"].replace("_", " ").upper()
    target = f"#{target_id}" if target_id is not None else "--"
    return f"Track {tracking['tracking_frame']} | Target {target} | {state}"


def draw_tracking_marker(frame, tracking, image_size):
    """Distinguish a cached or rejected target position from a usable target."""
    status = tracking["tracking_status"]
    if status not in ("target_missing", "position_rejected"):
        return
    entry = next((hole for hole in tracking["tracking_holes"]
                  if hole["hole_id"] == tracking["target_hole_id"]), None)
    if entry is None or entry["u_px"] is None:
        return
    u, v = entry["u_px"], entry["v_px"]
    source_width, source_height = image_size
    if not (0 <= u < source_width and 0 <= v < source_height):
        return
    height, width = frame.shape[:2]
    point = (min(round(u * width / source_width), width - 1),
             min(round(v * height / source_height), height - 1))
    color = (215, 100, 255)
    for start in range(0, 360, 60):
        cv2.ellipse(frame, point, (20, 20), 0, start, start + 34, color, 2, cv2.LINE_AA)
    state = "LAST SEEN" if status == "target_missing" else "REJECTED"
    label = f"#{entry['hole_id']} {state}"
    (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .55, 1)
    position = (max(0, min(point[0] + 22, width - text_width - 2)),
                max(text_height + 2, min(point[1] - 15, height - 2)))
    cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1, cv2.LINE_AA)


def save_detection_image(img_path, hole, bbox=None, holes=None, *, tracking=None):
    """在对应原图上绘制检测结果，另存为 *_detected 图片，不影响伺服输入。"""
    try:
        frame = read_captured_image(img_path)
        if frame is None:
            raise OSError("无法读取原图")
        height, width = frame.shape[:2]
        if holes is None:
            holes = () if hole is None else ((hole, bbox),)
        image_size = (width, height)
        _publish_detection_preview(hole, bbox, image_size, holes, tracking=tracking)
        context = current_recording()
        if context is not None and (context.image_mode != "all" or context.reference(img_path) is None):
            return None
        frame = frame.copy()
        target_id = tracking["target_hole_id"] if tracking is not None and hole is not None else None
        draw_detection_holes(frame, holes, target_id=target_id)
        if tracking is not None:
            draw_tracking_marker(frame, tracking, image_size)
        labelled_holes = holes.items() if isinstance(holes, dict) else enumerate(holes, 1)
        for index, (observed, _) in labelled_holes:
            u, v, conf = observed
            du, dv = u - width / 2.0, v - height / 2.0
            print(f"[IBVS] 孔 #{index}: u={u:.2f}, v={v:.2f}, conf={conf:.3f}, "
                  f"du={du:+.2f}, dv={dv:+.2f}, distance={np.hypot(du, dv):.2f} px")
        center_x, center_y = width / 2.0, height / 2.0
        center = (int(center_x), int(center_y))
        cv2.drawMarker(frame, center, (255, 180, 0), cv2.MARKER_CROSS, 40, 2)
        labels = [f"Image center: ({center_x:.1f}, {center_y:.1f})"]
        if tracking is not None:
            labels.append(tracking_overlay_label(tracking))
        color = (0, 255, 0)
        if hole is None:
            labels.append("Target unavailable" if holes else "No hole detected")
            color = (0, 0, 255)
        else:
            u, v, conf = hole
            labels.extend((f"Hole: u={u:.2f}, v={v:.2f}", f"Confidence: {conf:.3f}"))
            if 0 <= u < width and 0 <= v < height:
                point = (int(round(u)), int(round(v)))
                point = (min(point[0], width - 1), min(point[1], height - 1))
                if tracking is None:
                    cv2.circle(frame, point, 12, color, 2, cv2.LINE_AA)
                    cv2.drawMarker(frame, point, color, cv2.MARKER_CROSS, 24, 2)
                du, dv = u - center_x, v - center_y
                labels.append(f"Error: du={du:+.2f}, dv={dv:+.2f}, "
                              f"norm={np.hypot(du, dv):.2f} px")
            else:
                labels.append("Hole coordinates outside image")
                color = (0, 0, 255)

        # OpenCV 默认字体不支持中文，图片内使用英文标签，日志仍用中文。
        font_scale = max(0.5, min(width / 1600.0, 1.2))
        thickness = max(1, round(font_scale * 2))
        line_height = round(36 * font_scale)
        for index, label in enumerate(labels, 1):
            position = (20, index * line_height)
            cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
            cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, color, thickness, cv2.LINE_AA)

        stem, extension = os.path.splitext(os.fspath(img_path))
        annotated_path = stem + "_detected" + extension
        if context is not None:
            write_image(annotated_path, frame)
            context.record("image_overlay", capture_id=Path(img_path).stem, role="detection",
                           artifact=context.reference(annotated_path))
        elif not cv2.imwrite(annotated_path, frame):
            raise OSError("写入标注图片失败")
    except (OSError, cv2.error) as error:
        print(f"[IBVS] 检测标注保存失败，原图保留: {img_path}: {error}")
        return None
    print(f"[IBVS] 检测标注已保存: {annotated_path}")
    return annotated_path


def capture_detection_image(prefix):
    """对准/偏移留图单独检测，标注只使用这张照片的结果。"""
    # AF 全程开启；同高度留图不重新设置 AF 属性。
    img_path = capture_one_image(prefix=prefix, autofocus=False)
    if img_path:
        try:
            detect_hole(img_path)
        except DetectionAPIError as error:
            # 留图用于诊断；检测协议异常不改变已经完成的运动结果。
            print(f"[IBVS] {prefix} 留图检测失败，原图保留: {error}")
    return img_path


def detect_nearest_hole(img_path):
    return detect_hole(img_path, _nearest=True)


def _request_detection(img_path, url, params):
    started = time.perf_counter()
    response, payload, failure = None, None, None
    try:
        response = post_image_file(url, img_path, params=params, timeout=3)
        payload = read_yolo_response(response, url)
        if payload.get("code") != 200:
            print("检测接口返回异常:", payload)
            return None
        return payload
    except (OSError, requests.RequestException, YoloRequestError) as e:
        failure = e
        print("YOLO后端连接/上传图片失败:", e)
        return None
    except DetectionAPIError as error:
        failure = error
        raise
    finally:
        record_request(url, img_path, started, payload=payload, error=failure, params=params,
                       http_status=response.status_code if response is not None else None)


def _parse_detection_response(response, url):
    try:
        resp_json = read_yolo_response(response, url)
    except YoloRequestError as error:
        print(error)
        return None
    if resp_json.get("code") != 200:
        print("检测接口返回异常:", resp_json)
        return None
    return resp_json


def detect_hole(img_path, target_hint=None, *, _nearest=False, with_bbox=False):
    """调用单孔检测并保存标注；无孔/临时故障返回 None，协议错误抛出异常。"""
    _publish_detection_preview()
    url = usb_hole_endpoint(YOLO_API_URL, "nearest_hole") if _nearest else YOLO_API_URL
    resp_json = _request_detection(img_path, url, {"conf": CONF_THRESH})
    if resp_json is None:
        return None
    data = resp_json.get("data")
    if _nearest:
        if not isinstance(data, dict) or "hole" not in data:
            raise DetectionAPIError("最近孔响应缺少 data.hole")
        data = {"max_conf_hole": data["hole"]}
    holes = parse_detection_holes(data)
    # Keep the service's single-hole selection authoritative; extra holes are display data.
    selected = (parse_detection_holes({"max_conf_hole": data["max_conf_hole"]})
                if "max_conf_hole" in data else holes)
    if not selected:
        print("未检测到置信度合格的孔洞")
        save_detection_image(img_path, None)
        return None
    hole, bbox = (selected[0] if "max_conf_hole" in data
                  else max(selected, key=lambda item: item[0][2]))
    holes = holes or selected
    save_detection_image(img_path, hole, bbox, holes)
    if target_hint is not None and np.linalg.norm(np.asarray(hole[:2]) - target_hint) > 40.0:
        print("[IBVS] 返回孔超出预测位置关联范围，不切换控制目标")
        return None
    return (hole, bbox) if with_bbox else hole


class SingleHoleDetection:
    """Low-view observations with a local sequence and the high-view task ID."""

    def __init__(self, target_id):
        self.target_id = target_id
        self.frame_number = 0
        self.last_measurement_bbox = None
        self.last_measurement_backend_id = None
        self.last_measurement_direct = False

    def measure(self, image_path, *, target_hint=None):
        self.frame_number += 1
        self.last_measurement_bbox = None
        self.last_measurement_direct = False
        result = detect_hole(image_path, target_hint, with_bbox=True) if image_path else None
        if result is None:
            return None
        hole, self.last_measurement_bbox = result
        self.last_measurement_direct = True
        return hole


class HoleTrackingSession:
    """Share one backend hole template across all fastening cycles of a workpiece."""

    def __init__(self, record=None):
        self.detection_url = usb_hole_endpoint(YOLO_API_URL, "detect")
        self.url = usb_hole_endpoint(self.detection_url, "track")
        self.refine_url = refinement_url(self.detection_url, CIRCLE_REFINE_URL) if FINE_ENABLED else None
        self.session_id = uuid4().hex
        self.target_id = None
        self.completed_ids = set()
        self.frame_number = 0
        self.record = record
        self._recovery_frame = None
        self._recovery_hole = None
        self._recovery_id = None
        self._backend_aliases = {}
        self._recovered_backend_id = None
        self._recovery_source = None
        self.last_measurement_bbox = None
        self.last_measurement_direct = False
        self.last_measurement_backend_id = None

    def _recover_target(self, frame, visible_holes=None, *, image_path=None):
        """Confirm the same physical hole with image motion plus a fresh ROI detection."""
        self._recovered_backend_id = None
        self._recovery_source = None
        if self._recovery_frame is None or self._recovery_id != self.target_id:
            return None
        from hole_reacquisition import locate_same_hole
        hint = locate_same_hole(self._recovery_frame, frame, self._recovery_hole[:2])
        if hint is None:
            print("[TrackAll] 同孔恢复：图像关联未通过，等待新帧")
            return None
        candidates = [(key, value) for key, value in (visible_holes or {}).items()
                      if key not in self.completed_ids and
                      np.linalg.norm(np.asarray(value[0][:2])-hint) <= 20]
        if len(candidates) == 1:
            self._recovered_backend_id, selected = candidates[0]
            self._recovery_source = "image_verified_backend_alias"
            return selected
        if len(candidates) > 1:
            print("[TrackAll] 同孔恢复：匹配位置存在多个候选，拒绝歧义关联")
            return None
        height, width = frame.shape[:2]
        x, y = np.rint(hint).astype(int)
        tried_regions = set()
        for radius in (250, 400, 650):
            left, top = max(0, x-radius), max(0, y-radius)
            right, bottom = min(width, x+radius+1), min(height, y+radius+1)
            bounds = (left, top, right, bottom)
            if bounds in tried_regions:
                continue
            tried_regions.add(bounds)
            roi = frame[top:bottom, left:right]
            encoded_ok, encoded = cv2.imencode(".jpg", roi)
            if not encoded_ok:
                return None
            content = encoded.tobytes()
            context = current_recording()
            roi_bounds = list(map(int, bounds))
            artifact = context.store_roi(image_path, content, roi_bounds) if context is not None else None
            started = time.perf_counter()
            try:
                response = post_image(self.detection_url, "target_recovery.jpg", content,
                                      params={"conf": CONF_THRESH}, timeout=3)
            except requests.RequestException as error:
                record_request(self.detection_url, image_path, started, error=error,
                               roi_bounds=roi_bounds, roi_artifact=artifact)
                print(f"[TrackAll] 同孔恢复：检测服务请求失败，停止本帧恢复: {error}")
                return None
            try:
                payload = _parse_detection_response(response, self.detection_url)
            except DetectionAPIError as error:
                record_request(self.detection_url, image_path, started, error=error,
                               roi_bounds=roi_bounds, roi_artifact=artifact, http_status=response.status_code)
                raise
            record_request(self.detection_url, image_path, started, payload=payload,
                           roi_bounds=roi_bounds, roi_artifact=artifact, http_status=response.status_code)
            if payload is None:
                return None
            data = payload.get("data")
            if not isinstance(data, dict) or "max_conf_hole" not in data:
                raise DetectionAPIError("局部检测缺少 data.max_conf_hole")
            if data["max_conf_hole"] is not None:
                break
            print(f"[TrackAll] 同孔恢复：图像匹配位置=({x},{y})，"
                  f"ROI={roi.shape[1]}x{roi.shape[0]}，检测无目标，尝试下一视野")
        else:
            print("[TrackAll] 同孔恢复：全部局部视野均无检测结果，不使用纯预测坐标控制")
            return None
        hole, bbox = _parse_detection_hole(data["max_conf_hole"])
        u, v, confidence = hole
        if not (0 <= u < roi.shape[1] and 0 <= v < roi.shape[0] and confidence >= CONF_THRESH):
            return None
        hole = (u+left, v+top, confidence)
        if np.linalg.norm(np.asarray(hole[:2])-hint) > 20:
            print(f"[TrackAll] 同孔恢复：检测孔偏离图像匹配位置，拒绝换孔: {hole[:2]}, hint={hint.tolist()}")
            return None
        if bbox is not None:
            bbox = (bbox[0]+left, bbox[1]+top, bbox[2]+left, bbox[3]+top)
        self._recovery_source = "image_verified_roi_detection"
        return hole, bbox

    def measure(self, img_path, *, select_nearest=False, target_hint=None, association_px=40.0,
                recover=False, conf_threshold=None):
        self.frame_number += 1
        _publish_detection_preview()
        frame = read_captured_image(img_path) if img_path else None
        height, width = frame.shape[:2] if frame is not None else (None, None)
        observations, visible_holes = [], {}

        def finish(status, selected=None, message=None):
            self.last_measurement_bbox = selected[1] if selected is not None else None
            self.last_measurement_direct = selected is not None and message is None
            self.last_measurement_backend_id = next(
                (row["backend_hole_id"] for row in observations if row["hole_id"] == self.target_id),
                None) if selected is not None else None
            capture = capture_details(img_path)
            details = dict(tracking_session_id=self.session_id, tracking_frame=self.frame_number,
                           tracking_status=status, target_hole_id=self.target_id,
                           image_path=capture["image_path"],
                           image_width_px=width, image_height_px=height, tracking_holes=observations)
            if self.record is not None:
                self.record("tracking_frame", message=message, **details)
            context = current_recording()
            if context is not None:
                context.record("tracking_result", capture_id=capture["capture_id"],
                               message=message, tracking_frame=self.frame_number,
                               tracking_session_id=self.session_id, tracking_status=status,
                               target_hole_id=self.target_id)
            print(f"[TrackAll] {tracking_overlay_label(details)} | visible={len(visible_holes)} "
                  f"| session={self.session_id} | image={capture['image_path'] or '--'} "
                  f"| capture={capture['capture_id'] or '--'}")
            hole, bbox = selected if selected is not None else (None, None)
            if selected is not None and recover:
                self._recovery_frame = frame.copy()
                self._recovery_hole = hole
                self._recovery_id = self.target_id
            if frame is not None:
                overlay_holes = visible_holes
                if status == "position_rejected":
                    overlay_holes = {key: value for key, value in visible_holes.items() if key != self.target_id}
                save_detection_image(img_path, hole, bbox, overlay_holes, tracking=details)
            return hole

        if frame is None:
            return finish("capture_failed", message="追踪原图未拍到或无法读取")
        try:
            if (width, height) != (CAM_WIDTH, CAM_HEIGHT):
                raise DetectionAPIError(f"追踪图像分辨率 {width}×{height} 与 IBVS 配置不一致")
            response = _request_detection(img_path, self.url, {
                "session_id": self.session_id,
                "conf": CONF_THRESH if conf_threshold is None else conf_threshold,
            })
            if response is not None:
                observations, visible_holes = self._parse_holes(response.get("data"), width, height)
        except DetectionAPIError as error:
            finish("protocol_error", message=str(error))
            raise
        if response is None:
            return finish("request_failed", message="追踪请求未返回可用结果")

        newly_locked = self.target_id is None and select_nearest and bool(visible_holes)
        if newly_locked:
            nearest = min((item for item in observations if item["status"] == "visible"),
                          key=lambda item: (item["distance_px"], item["hole_id"]))
            self.target_id = nearest["hole_id"]

        if self.target_id is None:
            return finish("no_target")
        selected = visible_holes.get(self.target_id)
        recovered = False
        if selected is None and recover:
            try:
                selected = self._recover_target(frame, visible_holes, image_path=img_path)
            except cv2.error as error:
                print(f"[TrackAll] 同孔图像验证失败: {error}")
            except DetectionAPIError as error:
                finish("protocol_error", message=str(error))
                raise
            if selected is not None:
                recovered = True
                visible_holes[self.target_id] = selected
                if self._recovered_backend_id is not None:
                    visible_holes.pop(self._recovered_backend_id, None)
                observations = [item for item in observations
                                if item["hole_id"] not in (self.target_id, self._recovered_backend_id)]
                u, v, conf = selected[0]
                observations.append(dict(hole_id=self.target_id, status="visible", u_px=u, v_px=v,
                    confidence=conf, distance_px=math.hypot(u-width/2, v-height/2),
                    source=self._recovery_source, backend_hole_id=self._recovered_backend_id))
        if selected is None:
            return finish("target_missing")
        if target_hint is not None:
            deviation = float(np.linalg.norm(np.asarray(selected[0][:2]) - target_hint))
            if deviation > association_px:
                return finish("position_rejected", message=f"偏离预测 {deviation:.2f} px，门限 {association_px:g} px")
        message = None
        if recovered:
            if self._recovered_backend_id is not None:
                self._backend_aliases[self._recovered_backend_id] = self.target_id
            message = (f"{self._recovery_source}: backend_id={self._recovered_backend_id}, "
                       f"logical_id={self.target_id}")
            print(f"[TrackAll] 同孔恢复成功 | {message}")
        return finish("locked" if newly_locked else "tracked", selected,
                      message=message)

    def _parse_holes(self, data, width, height):
        if not isinstance(data, dict) or not isinstance(data.get("holes"), list):
            raise DetectionAPIError("追踪响应缺少数组 data.holes")

        observations = []
        visible_holes = {}
        seen_ids = set()
        for item in data["holes"]:
            hole_id = item.get("hole_id") if isinstance(item, dict) else None
            if (type(hole_id) is not int or hole_id <= 0 or hole_id in seen_ids
                    or type(item.get("missing")) is not bool):
                raise DetectionAPIError("追踪响应包含无效或重复的 hole_id，或缺少布尔值 missing")
            seen_ids.add(hole_id)
            backend_id = hole_id
            hole_id = self._backend_aliases.get(backend_id, backend_id)
            status = "completed" if hole_id in self.completed_ids else "missing" if item["missing"] else "visible"
            try:
                hole, bbox = _parse_detection_hole(item)
            except DetectionAPIError:
                if status == "visible":
                    raise
                # Rejected/cached records never enter the controller.
                hole = (None, None, None)
            u, v, conf = hole
            if status == "visible" and not (0 <= u < width and 0 <= v < height):
                status = "outside_image"
            if status == "visible" and (hole_id not in visible_holes or conf > visible_holes[hole_id][0][2]):
                visible_holes[hole_id] = (hole, bbox)
            distance = math.hypot(u - width / 2, v - height / 2) if u is not None else None
            observation = dict(hole_id=hole_id, status=status, u_px=u, v_px=v,
                               confidence=conf, distance_px=distance, backend_hole_id=backend_id)
            existing = next((row for row in observations if row["hole_id"] == hole_id), None)
            if existing is None:
                observations.append(observation)
            elif status == "visible" and (existing["status"] != "visible" or conf > existing["confidence"]):
                existing.update(observation)
        return observations, visible_holes

    def complete_target(self):
        if self.target_id is None:
            raise RuntimeError("没有锁定的孔位，无法记录装配完成")
        self.completed_ids.add(self.target_id)
        self.target_id = None
        self._recovery_frame = self._recovery_hole = self._recovery_id = None


# ======================== 阶段1：视觉伺服对准 ========================
@visualize_alignment
def servo_align(robot, tcp_offset):
    # 反复拍图检测再微调，直到孔心落进图像中心附近
    # 返回对准那一刻的TCP位姿，后面偏移就以它为基准
    matrix = np.asarray(J, dtype=float)
    if matrix.shape != (2, 2) or not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 1e6:
        raise ValueError("粗对准 J 必须是非奇异、有限的 2×2 矩阵")
    controller = create_servo_controller(max_step_mm=COARSE_MAX_STEP_MM)
    robot._phase("servo_align")
    robot._sample_feedback()
    # 刚走到拍照位，先等待画面稳定；连续 AF 在后续伺服期间保持开启。
    trigger_autofocus(force=True, required=True)
    failures = 0
    target_hint = None
    for iteration in range(1, COARSE_MAX_ITERATIONS + 1):
        robot._vision_iteration = iteration
        img_path = capture_one_image()
        hole = (detect_hole(img_path, target_hint) if target_hint is not None
                else detect_hole(img_path)) if img_path else None
        if hole is None:
            controller.detection_lost()
            record_measurement(img_path, iteration, "box_center", accepted=False)
            robot._record("detection_failed", iteration=iteration, message="capture or detection unavailable")
            failures += 1
            if failures >= COARSE_MAX_FAILURES:
                raise RuntimeError("粗对准连续拍照/检测失败")
            time.sleep(0.2)
            continue
        failures = 0
        frame = read_captured_image(img_path)
        if frame is None or (frame.shape[1], frame.shape[0]) != (CAM_WIDTH, CAM_HEIGHT):
            raise RuntimeError("粗对准原图分辨率与配置不一致")
        u, v, conf = hole
        if not (0 <= u < CAM_WIDTH and 0 <= v < CAM_HEIGHT and conf >= CONF_THRESH):
            raise RuntimeError("粗对准坐标或置信度无效")
        print(f"🎯 检测到目标: u={u:.1f}, v={v:.1f}, conf={conf:.3f}")

        e = np.array([[u - cx], [v - cy]])
        record_measurement(img_path, iteration, "box_center", accepted=True)
        robot._record("vision", iteration=iteration, u_px=u, v_px=v, confidence=conf,
                      error_u_px=float(e[0, 0]), error_v_px=float(e[1, 0]),
                      error_norm_px=float(np.linalg.norm(e)))
        record_alignment("coarse_measurement", iteration=iteration, center=[u, v],
                         error_px=float(np.linalg.norm(e)), confidence=conf, target_uv=[cx, cy])
        if np.linalg.norm(e) < ALIGN_TOL_PX:
            if FINE_ENABLED:
                return fine_align(robot, tcp_offset, hole)
            print("✅ 已对准中心！")
            aligned_tcp = robot.get_current_tcp_pose()
            robot._sample_feedback()
            print(f"对准时 TCP: [{', '.join(f'{p:.2f}' for p in aligned_tcp)}]")
            return aligned_tcp

        step = controller.step(e.ravel())
        dx, dy = map(float, step.selected)
        record_alignment("coarse_control", iteration=iteration, **step.telemetry())
        print(f"伺服微调: gain={step.effective_gain:.4f}, limit={step.step_limit_mm:.3f} mm, "
              f"dx={dx:.3f}, dy={dy:.3f}")

        current_tcp = robot.get_current_tcp_pose()
        target_tcp = [
            current_tcp[0] + dx,
            current_tcp[1] + dy,
            current_tcp[2],
            current_tcp[3],
            current_tcp[4],
            current_tcp[5]
        ]
        robot._record("control", iteration=iteration, target_tcp=target_tcp, **step.telemetry())
        robot._record("tcp_target", target_tcp=target_tcp)

        target_flange = robot.tcp_pose_to_flange_pose(target_tcp, tcp_offset)
        current_joints = robot.get_current_joints()
        target_joints = robot.inverse_kinematics_by_flange_pose(target_flange, current_joints)

        robot.move_to_joint(target_joints, speed=20, acc=20)
        robot.wait_arrive()
        if FINE_ENABLED:
            actual = np.asarray(robot.get_current_tcp_pose())
            target_hint = np.array([u, v]) + matrix @ (actual[:2] - current_tcp[:2])
        time.sleep(0.2)
    raise RuntimeError("粗对准达到最大轮数，禁止后续精调与偏移")

# ======================== 阶段2：从对准位置偏移过去 ========================
def move_offset(robot, tcp_offset, aligned_tcp):
    robot._phase("assembly_offset")
    # 在对准点位上叠加 OFFSET_X/Y/Z，姿态保持不动
    target_tcp = [
        aligned_tcp[0] + OFFSET_X,
        aligned_tcp[1] + OFFSET_Y,
        aligned_tcp[2] + OFFSET_Z,
        aligned_tcp[3],
        aligned_tcp[4],
        aligned_tcp[5]
    ]
    print(f"\n对准后偏移: dx={OFFSET_X:.2f}, dy={OFFSET_Y:.2f}, dz={OFFSET_Z:.2f} mm")
    print(f"目标 TCP: [{', '.join(f'{p:.2f}' for p in target_tcp)}]")
    robot._record("tcp_target", target_tcp=target_tcp)

    target_flange = robot.tcp_pose_to_flange_pose(target_tcp, tcp_offset)
    current_joints = robot.get_current_joints()
    target_joints = robot.inverse_kinematics_by_flange_pose(target_flange, current_joints)

    robot.move_to_joint(target_joints, speed=20, acc=20)
    robot.wait_arrive()

    final_tcp = robot.get_current_tcp_pose()
    robot._sample_feedback()
    print(f"✅ 偏移完成，当前 TCP: [{', '.join(f'{p:.2f}' for p in final_tcp)}]")
    return final_tcp

# ======================== 主程序 ========================
def main(telemetry=None):
    if not init_camera(cam_index=0):
        return -1

    robot = None
    try:
        robot = RobotController()
        robot.telemetry = telemetry
        robot.fault_reset()
        time.sleep(0.5)
        robot.power_on()
        time.sleep(1)
        robot.enable()
        time.sleep(1)

        tcp_offset = robot.get_tcp_offset()

    except Exception as e:
        print("机械臂初始化失败：", e)
        if telemetry is not None:
            telemetry.record("task_failed", message=str(e))
        if robot is not None:
            robot.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        return -1

    try:
        print("\n===== 阶段1：视觉伺服对准 =====")
        aligned_tcp = servo_align(robot, tcp_offset)
        capture_detection_image(prefix="ALIGN")   # 对准状态留图并标注

        print("\n视觉伺服对准完成，等待 10 秒后开始从对准位置偏移...")
        time.sleep(10)

        print("\n===== 阶段2：对准后偏移 =====")
        move_offset(robot, tcp_offset, aligned_tcp)
        capture_detection_image(prefix="OFFSET")  # 偏移到位后留图并标注

        print("\n🎉 对准 + 偏移全流程跑完")
        return 0

    except KeyboardInterrupt:
        print("\n手动停止程序")
        raise
    except Exception as err:
        print("程序运行异常：", err)
        if telemetry is not None:
            telemetry.record("visual_failed", message=str(err))
        return -1
    finally:
        # 释放所有资源
        if robot is not None:
            robot.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        print("相机、机械臂资源已全部释放")


if __name__ == '__main__':
    from servo_telemetry import run_visualized

    raise SystemExit(run_visualized(main, {
        "entrypoint": "IBVS_align_offset", "controller": "fixed-J bounded variable-gain IBVS",
        "jacobian_px_per_mm": J.tolist(), "gain": SERVO_GAIN,
        "align_tol_px": ALIGN_TOL_PX, "conf_thresh": CONF_THRESH,
        "camera_size": [CAM_WIDTH, CAM_HEIGHT],
        "assembly_offset_mm": [OFFSET_X, OFFSET_Y, OFFSET_Z],
    }, configure_controller=configure_servo,
       add_arguments=lambda parser: configure_alignment(parser=parser),
       configure_run=configure_alignment))
