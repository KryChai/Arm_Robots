#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@file robot_esd_pick_assembly_task.py
@brief 机械臂与电动螺丝刀协同拾取和装配螺丝控制程序
@details 连接机械臂和电动螺丝刀后，
         拍照位置->中间节点1/2/3->吸取螺丝->经节点3/2/1返回拍照位置->螺孔正上方
         ->视觉伺服对准->从对准位置偏移->执行装配螺丝操作
"""
# - ✅ 运动到拍照位置
# - ✅ 依次运动到中间节点 1、2、3
# - ✅ 运动到吸螺丝准备位置
# - ✅ 运动到吸螺丝位置
# - ✅ 吸取螺丝
# - ✅ 等待 2 秒
# - ✅ 运动到吸螺丝准备位置
# - ✅ 批头原地正转 2 秒后停止，不发送下压指令
# - ✅ 依次运动到中间节点 3、2、1，返回拍照位置
# - ✅ 运动到示教确认的螺孔正上方关节位置
# - ✅ 视觉伺服对准孔洞
# - ✅ 从对准位置偏移到装配位置
# - ✅ 保持 X/Y 和姿态不变，低速直线运动到 Z=104.93 mm
# - ✅ 等待 1 分钟
# - ✅ 电批下压推进螺丝
# - ✅ 等待 4 秒
# - ✅ 放置螺丝
# - ✅ 启动电批拧紧
# - ✅ 按配置等待拧紧（默认 3.5 秒）
# - ✅ 停止拧紧
# - ✅ 等待 1 秒
# - ✅ 释放电批头收回
# - ✅ 等待 2 秒步骤 16）
# - ✅ 运动到完成位置（可选）

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# ============== cgxiapi SDK 环境自举 ==============
# 厂商 cgxiapi.so 按 Python 3.12 的 ABI 编译（引用 Py_Version），并依赖
# cgxiSDK 目录内的同名动态库；lib/cgxiapi.so 则是 Python 3.7 的旧构建。
# 解释器或库搜索路径不匹配时，导入会报 undefined symbol / cannot open shared object。
_CGXI_PYTHON_VERSION = (3, 12)
_CGXI_BOOTSTRAP_ENV = "_CGXI_SDK_BOOTSTRAP"


def _bootstrap_cgxi_sdk():
    """在 import cgxiapi 之前准备好 sys.path、LD_LIBRARY_PATH 和解释器版本。"""
    # Windows 使用现有 pyd；已加载的 SDK 也无需再次执行 Linux 自举。
    if sys.platform != "linux" or "cgxiapi" in sys.modules:
        return
    script_dir = Path(__file__).resolve().parent
    sdk_dir = next(
        (
            path
            for path in (script_dir / "cgxiSDK", script_dir.parent / "robotic-arm-control-software")
            if (path / "cgxiapi.so").is_file()
        ),
        None,
    )
    if sdk_dir is None:
        raise ImportError("未找到 cgxiapi.so，请确认 cgxiSDK 目录完整")
    sdk = str(sdk_dir)

    # 放到 sys.path 最前，避免 PYTHONPATH 中 Python 3.7 构建的 cgxiapi.so 被优先加载。
    if not sys.path or sys.path[0] != sdk:
        sys.path.insert(0, sdk)

    # 普通导入时只准备模块搜索路径，正式命令行入口可以重启解释器。
    entrypoint = Path(sys.argv[0]).resolve()
    assembly_entrypoints = (
        script_dir / "rotary_assembly" / "workflow.py",
        script_dir / "cover_assembly" / "workflow.py",
        script_dir / "robot_esd_pick_assembly_cover_task.py",
    )
    if __name__ != "__main__" and entrypoint not in assembly_entrypoints:
        return

    ld_dirs = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
    if sys.version_info[:2] == _CGXI_PYTHON_VERSION and sdk in ld_dirs:
        return

    if os.environ.get(_CGXI_BOOTSTRAP_ENV) == "1":
        raise RuntimeError(
            f"cgxiapi.so 需要 Python {_CGXI_PYTHON_VERSION[0]}.{_CGXI_PYTHON_VERSION[1]}，"
            f"当前为 {sys.version.split()[0]}，且 LD_LIBRARY_PATH 需包含 {sdk}。"
        )

    python = sys.executable
    if sys.version_info[:2] != _CGXI_PYTHON_VERSION:
        candidates = (
            os.environ.get("CGXI_PYTHON"),
            str(Path.home() / "miniconda3/envs/app_env/bin/python3.12"),
        )
        python = next((c for c in candidates if c and Path(c).is_file()), python)

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join([sdk] + [p for p in ld_dirs if p != sdk])
    env[_CGXI_BOOTSTRAP_ENV] = "1"
    print(f"[SDK] 使用 Python 解释器: {python}", flush=True)
    os.execve(python, [python, str(entrypoint), *sys.argv[1:]], env)


_bootstrap_cgxi_sdk()

if __name__ == "__main__":
    from run_logging import enable_run_logging

    enable_run_logging(__file__)

import cgxiapi
import basestruct
import time
import threading
import numpy as np
import IBVS_align_offset as ibvs
from contextvars import copy_context
from experiment_recording import current_recording, record_measurement, timed_operation
from camera_config import open_camera
from rotary_assembly.waypoints import (
    APPROACH_PICKUP_JOINT_ANGLES, ASSEMBLY_OFFSET_MM, FINISH_JOINT_ANGLES,
    INTERMEDIATE_JOINT_ANGLES, PHOTO_JOINT_ANGLES, PICKUP_JOINT_ANGLES,
    SCREW_HOLE_JOINT_ANGLES, SCREW_HOLE_TCP_REFERENCE_POSE,
)
from ctypes import *
from typing import Optional
from electric_screwdriver import ElectricScrewdriver


# ============== 配置结构 ==============
class ESDConfig:
    """
    @brief 电批配置结构
    @details 封装电批控制的 IO 索引和机械臂句柄
    """
    def __init__(self, dio_index, robot_handle):
        self.dio_index = dio_index
        self.robot_handle = robot_handle


# ============== 全局配置参数 ==============
DIO_0 = 0  # 数字 IO 索引 0（放置螺丝）
DIO_2 = 2  # 数字 IO 索引 2（电批下压/释放）
ESD_TIGHTENING_DURATION_S = 3.5  # 持续拧紧时间（秒），支持小数；现场按松紧程度调整
ESD_PICKUP_SPIN_DURATION_S = 2.0  # 吸取后回到准备位置，批头正转时间（秒）

# 配置实例
push_esd_cfg: Optional[ESDConfig] = None      # 电批下压推进螺丝配置
place_screw_cfg: Optional[ESDConfig] = None   # 放置螺丝配置
release_esd_cfg: Optional[ESDConfig] = None   # 释放电批头收回配置
pickup_screw_cfg: Optional[ESDConfig] = None  # 吸取螺丝配置


# 沿用 IBVS_align_offset.py 的相机分辨率、检测接口、J、增益、对准阈值和默认偏移。
# J 的单位应为像素/mm，运行前需按当前相机安装方向、姿态和高度标定。
ASSEMBLY_CAMERA_INDEX = 0
CAMERA_PREVIEW_WIDTH = 1280
CAMERA_PREVIEW_HEIGHT = 720
CAMERA_DETECTION_TTL_S = 1.5  # 最新检测结果的显示期限，不代表逐视频帧推理
ASSEMBLY_SERVO_SPEED = 20
ASSEMBLY_SERVO_ACC = 20
ASSEMBLY_MAX_SERVO_ITERATIONS = 100
ASSEMBLY_MAX_DETECTION_FAILURES = 3
ASSEMBLY_MAX_STEP_MM = 2.0
ASSEMBLY_SERVO_GAIN = 0.50
ASSEMBLY_SERVO_MAX_GAIN = 0.80
ASSEMBLY_ARRIVAL_TIMEOUT_S = 10.0
ASSEMBLY_TARGET_Z_MM = 124.56
ASSEMBLY_Z_SPEED = 10
ASSEMBLY_Z_ACC = 10


# 新拍照姿态 Z≈534 mm、Rx/Ry/Rz≈(69.98,-68.19,68.18) deg，单位 px/mm。
# 旧二维 J 经 183149_425002 -> 184130_085038 平面图像映射离线换算，16 个内点。
# 184039 日志实际位移 (-49.74,23.76) mm：预测图像位移 (323.41,142.96) px，
# 同孔原图匹配约 (324.70,145.65) px。仅为固定初始估计，尚需新姿态小步真机验证。
# 高位默认不设固定步长上限，明显反向响应时停止。
COARSE_J = np.array([[-6.40, 0.22], [0.12, 6.26]])
COARSE_MAX_STEP_MM = None  # None 表示直接使用增益和雅可比计算的位移
PHOTO_TRACK_CONF_THRESH = 0.7
COARSE_ALIGN_TOL_PX = 10.0  # 高位误差范数小于 10 px 时进入低位
COARSE_GAIN_MIN = 0.60      # 误差接近交接阈值时的增益
COARSE_GAIN_MAX = 0.85      # 远端增益上限
COARSE_GAIN_SCALE_PX = 200.0  # 增益随像素距离增长的尺度，越小增长越快
COARSE_SERVO_SPEED = 20
COARSE_SERVO_ACC = 20
COARSE_MAX_SERVO_ITERATIONS = 100
FINE_APPROACH_Z_MM = 141.24
FINE_APPROACH_Z_SPEED = 50  # 第一阶段粗调后，下降到精调高度的速度
FINE_APPROACH_Z_ACC = 20    # 上述下降运动的加速度
RETRACT_Z_SPEED = 50        # 装配后抬升回拍照高度，独立配置
RETRACT_Z_ACC = 20
ASSEMBLY_HOLE_COUNT = 12  # 支持的最大孔数
DEFAULT_HOLE_COUNT = 4
RUN_HOLE_COUNT = DEFAULT_HOLE_COUNT
# 已完成孔的精对准 TCP XY 防重复检查；应小于现场最小孔间距。
ASSEMBLY_DUPLICATE_TOL_MM = 2.0




class CameraPreview:
    """单线程独占相机采集和窗口；提供未叠加标记的新帧供 IBVS 拍照。"""

    WINDOW_NAME = "USB Camera"

    def __init__(self, camera_index=ASSEMBLY_CAMERA_INDEX):
        self.camera_index = camera_index
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread = None
        self._frame = None
        self._sequence = 0
        self._last_read_sequence = 0
        self._opened = False
        self._error = None
        self._show_window = True
        self._window_open = False
        self._detection = None
        self._circle = None
        self._focus_request = None
        self._continuous_af_ack = None
        self._manual_focus = None
        self._focus_preview = None

    def autofocus(self, settings):
        """Request focus on the sole capture-owner thread, then await fresh frames."""
        if self._manual_focus is not None:
            return dict(status="locked", mode="manual", focus=self._manual_focus, score=None)
        request = dict(settings=dict(settings), done=threading.Event(),
                       cancel=threading.Event(), result=None)
        return self._submit_focus_request(request, settings["timeout_s"] + 5)

    def _submit_focus_request(self, request, timeout):
        request["recording_context"] = copy_context()
        with self._condition:
            if not self._opened or self._stop.is_set():
                raise RuntimeError("相机采集器未运行")
            if self._focus_request is not None:
                raise RuntimeError("已有对焦请求正在执行")
            self._focus_request = request
        if not request["done"].wait(timeout=timeout):
            request["cancel"].set()
            raise TimeoutError("采集线程未在期限内完成对焦；驱动可能阻塞")
        return request["result"]

    def _change_focus(self, value):
        from assembly_learning.focus import CameraError

        request = dict(manual=value, done=threading.Event(), cancel=threading.Event(), result=None)
        try:
            result = self._submit_focus_request(request, timeout=8)
        except (RuntimeError, TimeoutError) as error:
            raise CameraError(str(error)) from error
        if result["status"] == "failed":
            raise CameraError(result["reason"])

    def set_manual_focus(self, value):
        self._change_focus(value)

    def get_current_focus(self):
        request = dict(read_focus=True, done=threading.Event(), cancel=threading.Event(), result=None)
        result = self._submit_focus_request(request, timeout=8)
        if result["status"] == "failed":
            raise RuntimeError(result["reason"])
        return result["focus"]

    def release_manual_focus(self):
        self._change_focus(None)

    def check_open(self):
        from assembly_learning.focus import CameraError

        if not self.isOpened():
            raise CameraError("观察学习时相机不可用")

    def fresh_frame(self):
        from assembly_learning.focus import CameraError

        ok, frame = self.read()
        if not ok:
            raise CameraError("等待观察学习的新原图超时")
        return frame

    def focus_samples(self, count):
        for _ in range(count):
            yield self.fresh_frame()

    def update_focus_preview(self, image=None, phase=None, focus=None, *, regions=(), score=None, best=None, points=()):
        with self._condition:
            self._focus_preview = None if image is None else (image, phase, focus, regions, score, best, points)

    def _perform_focus(self, capture, request):
        from camera_autofocus import focus_capture
        try:
            if request.get("read_focus"):
                value = capture.get(ibvs.cv2.CAP_PROP_FOCUS)
                if not np.isfinite(value) or not 0 <= value <= 1023:
                    raise RuntimeError("相机未提供有效的当前焦距档位，请在模块配置中指定初始档位")
                request["result"] = dict(status="read", focus=int(round(value)))
            elif "manual" in request:
                if request["cancel"].is_set() or self._stop.is_set():
                    raise RuntimeError("对焦请求已取消")
                value = request["manual"]
                af = int(value is None and ibvs.AUTOFOCUS_CONTINUOUS)
                if not capture.set(ibvs.cv2.CAP_PROP_AUTOFOCUS, af):
                    raise RuntimeError("相机驱动未确认自动对焦属性切换")
                if value is not None:
                    if not capture.set(ibvs.cv2.CAP_PROP_FOCUS, value):
                        raise RuntimeError(f"相机驱动拒绝对焦档位 {value}")
                    measured = capture.get(ibvs.cv2.CAP_PROP_FOCUS)
                    if not np.isfinite(measured) or abs(measured-value) > .5:
                        raise RuntimeError(f"相机对焦读回 {measured} 与请求档位 {value} 不一致")
                self._manual_focus = value
                self._continuous_af_ack = bool(af)
                request["result"] = dict(status="locked" if value is not None else "released")
            else:
                settings = dict(request["settings"])
                if settings.get("continuous"):
                    settings["enabled_ack"] = self._continuous_af_ack
                request["result"] = request.get("recording_context", copy_context()).run(focus_capture,
                    capture, settings, on_frame=lambda frame: self._display(frame, 0.),
                    cancelled=lambda: self._stop.is_set() or request["cancel"].is_set())
            if self._stop.is_set() or request["cancel"].is_set():
                request["result"] = dict(status="failed", reason="对焦请求已取消", score=None)
        except Exception as error:
            request["result"] = dict(status="failed", reason=str(error), score=None)
        finally:
            with self._condition:
                # No scan frames are published; the next normal capture is fresh.
                self._frame = None
                self._last_read_sequence = self._sequence
                self._focus_request = None
                request["done"].set()
                self._condition.notify_all()

    def update_circle(self, data):
        with self._condition:
            self._circle = (data, time.monotonic()) if isinstance(data, dict) else None

    def start(self):
        self._thread = threading.Thread(target=self._run, name="USB-Camera-Preview", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=15) or not self.isOpened():
            print(f"[USB相机] 预览采集启动失败: {self._error or '等待首帧超时'}")
            self.release()
            return False
        print("[USB相机] 实时预览已启动；ESC 或关闭窗口仅关闭预览，装配任务继续执行。")
        return True

    def isOpened(self):
        with self._condition:
            return self._opened and not self._stop.is_set()

    def read(self):
        """兼容 VideoCapture.read，每次等待新的原始帧，不重复返回旧帧。"""
        with self._condition:
            available = self._condition.wait_for(
                lambda: self._sequence > self._last_read_sequence
                or not self._opened or self._stop.is_set(),
                timeout=3,
            )
            if not available or not self._opened or self._stop.is_set():
                return False, None
            self._last_read_sequence = self._sequence
            return True, self._frame.copy()

    def update_detection(self, hole=None, bbox=None, image_size=None, holes=None, *, tracking=None):
        """检测线程发布显示数据，窗口仍由采集线程独占。"""
        if isinstance(holes, dict):
            observations = holes.copy()
        elif holes is not None:
            observations = tuple(holes)
        else:
            observations = () if hole is None else ((tuple(hole), bbox),)
        with self._condition:
            self._detection = None if hole is None and not observations and tracking is None else (
                None if hole is None else tuple(hole), bbox, image_size, time.monotonic(), observations, tracking,
            )

    @staticmethod
    def draw_preview(frame, fps, detection=None):
        """只在缩小的显示副本上绘制；坐标文字使用原始图像像素坐标。"""
        height, width = frame.shape[:2]
        view = ibvs.cv2.resize(frame, (CAMERA_PREVIEW_WIDTH, CAMERA_PREVIEW_HEIGHT))
        center = (CAMERA_PREVIEW_WIDTH // 2, CAMERA_PREVIEW_HEIGHT // 2)
        labels = (
            (f"Center (image): ({width // 2}, {height // 2})", (20, 40), (255, 0, 0)),
            (f"FPS: {fps:.1f}", (20, 80), (0, 255, 255)),
            (f"Image: {width} x {height} | ESC: close preview", (20, 120), (0, 255, 255)),
        )
        for label, position, color in labels:
            ibvs.cv2.putText(view, label, position, ibvs.cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        if detection is not None:
            hole, _, image_size, received_at, holes, tracking = detection
            age = time.monotonic() - received_at
            if image_size == (width, height) and 0 <= age <= CAMERA_DETECTION_TTL_S:
                target_id = tracking["target_hole_id"] if tracking is not None and hole is not None else None
                ibvs.draw_detection_holes(view, holes, image_size, target_id=target_id)
                if tracking is not None:
                    ibvs.draw_tracking_marker(view, tracking, image_size)
                    target_label = ibvs.tracking_overlay_label(tracking)
                elif hole is None:
                    target_label = "target unavailable"
                else:
                    u, v, conf = hole
                    target_label = f"target u={u:.1f}, v={v:.1f}, conf={conf:.3f}"
                label = f"Last detection: {len(holes)} holes | {target_label} | {age:.1f}s ago"
                ibvs.cv2.putText(view, label, (20, 160), ibvs.cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 255, 0), 2)
        # 中心十字最后绘制，防止多条连线遮住相机中心。
        ibvs.cv2.circle(view, center, 6, (0, 255, 0), -1)
        ibvs.cv2.line(view, (center[0] - 20, center[1]),
                      (center[0] + 20, center[1]), (0, 0, 255), 2)
        ibvs.cv2.line(view, (center[0], center[1] - 20),
                      (center[0], center[1] + 20), (0, 0, 255), 2)
        return view

    def _close_window(self):
        if self._window_open:
            try:
                ibvs.cv2.destroyWindow(self.WINDOW_NAME)
            except ibvs.cv2.error:
                pass  # 用户已通过标题栏关闭窗口。
            self._window_open = False

    def _display(self, frame, fps):
        if not self._show_window:
            return
        try:
            if not self._window_open:
                ibvs.cv2.namedWindow(self.WINDOW_NAME, ibvs.cv2.WINDOW_AUTOSIZE)
                self._window_open = True
            with self._condition:
                detection = self._detection
                circle = self._circle
                focus = self._focus_preview
            view = self.draw_preview(frame, fps, detection) if focus is None else self._draw_focus_preview(*focus)
            if focus is None and circle is not None and time.monotonic()-circle[1] < 1.5:
                from circle_preview import draw_circle_preview
                draw_circle_preview(view, circle[0], (frame.shape[1], frame.shape[0]))
            ibvs.cv2.imshow(self.WINDOW_NAME, view)
            key = ibvs.cv2.waitKey(1) & 0xFF
            visible = ibvs.cv2.getWindowProperty(self.WINDOW_NAME, ibvs.cv2.WND_PROP_VISIBLE)
            if key in (27, ord("q"), ord("Q")) or visible < 1:
                self._show_window = False
                self._close_window()
                print("[USB相机] 预览窗口已关闭，相机继续为视觉伺服提供图像。")
        except ibvs.cv2.error as error:
            self._show_window = False
            self._close_window()
            print(f"[USB相机] 预览显示失败，继续采集供视觉伺服使用: {error}")

    @staticmethod
    def _draw_focus_preview(image, phase, focus, regions, score, best, points):
        cv = ibvs.cv2
        height, width = image.shape[:2]
        view = cv.resize(image, (CAMERA_PREVIEW_WIDTH, CAMERA_PREVIEW_HEIGHT))

        def pixel(x, y):
            return (round(x * CAMERA_PREVIEW_WIDTH / width), round(y * CAMERA_PREVIEW_HEIGHT / height))

        for y, x in regions:
            cv.rectangle(view, pixel(x.start, y.start), pixel(x.stop-1, y.stop-1), (0, 255, 255), 1)
        for u, v in points:
            cv.circle(view, pixel(u, v), 3, (0, 255, 0), -1)
        label = f"{phase} | Focus {focus}"
        if score is not None:
            label += f" | Score {score:.1f}"
        if best is not None:
            label += f" | Best {best}"
        cv.putText(view, label, (15, 28), cv.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 255), 2, cv.LINE_AA)
        return view

    def _open_capture(self, attempts=2):
        """打开相机并强制 MJPG，保证输出分辨率与 IBVS 配置一致。"""
        expected = (ibvs.CAM_WIDTH, ibvs.CAM_HEIGHT)
        actual = None
        for _ in range(attempts):
            capture = open_camera(self.camera_index, ibvs.CAM_WIDTH, ibvs.CAM_HEIGHT)
            if not capture.isOpened():
                raise RuntimeError(f"无法打开 USB 相机 {self.camera_index}")

            ret, frame = capture.read()
            if ret and frame is not None:
                actual = frame.shape[1::-1]
                if actual == expected:
                    return capture
            capture.release()
        actual_text = f"{actual[0]}×{actual[1]}" if actual else "未知"
        raise RuntimeError(f"相机实际分辨率 {actual_text} 与视觉伺服配置 "
                           f"{ibvs.CAM_WIDTH}×{ibvs.CAM_HEIGHT} 不一致")

    def _run(self):
        capture = None
        try:
            capture = self._open_capture()
            if ibvs.AUTOFOCUS_CONTINUOUS:
                self._continuous_af_ack = bool(capture.set(ibvs.cv2.CAP_PROP_AUTOFOCUS, 1))
                print(f"[对焦] 全程连续自动对焦已请求开启，backend_ack={self._continuous_af_ack}")
            previous_time = None
            while not self._stop.is_set():
                with self._condition:
                    request = self._focus_request
                if request is not None:
                    self._perform_focus(capture, request)
                    if self._stop.is_set():
                        break
                ret, frame = capture.read()
                if not ret or frame is None:
                    raise RuntimeError("USB 相机读取画面失败")
                height, width = frame.shape[:2]
                if (width, height) != (ibvs.CAM_WIDTH, ibvs.CAM_HEIGHT):
                    raise RuntimeError(f"相机实际分辨率 {width}×{height} 与视觉伺服配置 "
                                       f"{ibvs.CAM_WIDTH}×{ibvs.CAM_HEIGHT} 不一致")
                now = time.perf_counter()
                fps = 1.0 / max(now - previous_time, 1e-9) if previous_time is not None else 0.0
                previous_time = now
                with self._condition:
                    self._frame = frame
                    self._sequence += 1
                    self._opened = True
                    self._condition.notify_all()
                self._ready.set()
                self._display(frame, fps)
        except Exception as error:
            self._error = str(error)
            print(f"[USB相机] 采集异常: {error}")
        finally:
            if capture is not None:
                capture.release()
            self._close_window()
            with self._condition:
                self._opened = False
                self._frame = None
                if self._focus_request is not None:
                    request = self._focus_request
                    request["result"] = dict(status="failed", reason="相机采集已结束", score=None)
                    request["cancel"].set()
                    request["done"].set()
                    self._focus_request = None
                self._condition.notify_all()
            self._ready.set()

    def release(self):
        self._stop.set()
        with self._condition:
            if self._focus_request is not None:
                request = self._focus_request
                request["cancel"].set()
                request["result"] = dict(status="failed", reason="相机正在关闭", score=None)
                request["done"].set()
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                print("[USB相机] 采集线程尚未退出，正在等待相机驱动结束读取。")


class _AssemblyRobotController(ibvs.RobotController):
    """复用任务已有句柄，不建立或销毁机械臂连接。"""

    def __init__(self, task):
        self.robotHandle = task.robot_handle
        self.task = task
        self.target_joints = None
        self.target_tcp = None

    @staticmethod
    def _check_result(result, action):
        code = getattr(result, "value", result)
        if code != basestruct.CRresult.sucess:
            raise RuntimeError(f"{action}失败，错误码: {code}")

    def get_state(self):
        state = basestruct.RobotStateData()
        result = cgxiapi.cr_get_robotStateData(self.robotHandle, byref(state))
        self._check_result(result, "读取机械臂状态")
        if not np.all(np.isfinite(list(state.tcpActualPose) + list(state.jointActualPos))):
            raise RuntimeError("机械臂反馈包含无效位姿或关节角")
        self.task._record("feedback", tcp=list(state.tcpActualPose),
                          joints=list(state.jointActualPos),
                          target_tcp=self.target_tcp, target_joints=self.target_joints)
        return state

    def ensure_ready(self):
        mode = self.get_state().robotMode.value
        ready_modes = (
            basestruct.RobotModes.Enable,
            basestruct.RobotModes.ProgramStop,
            basestruct.RobotModes.ProgramRun_MotionStop,
        )
        if mode not in ready_modes:
            raise RuntimeError(f"机械臂当前状态不允许开始视觉装配，robotMode={mode}")

    def get_tcp_msg(self):
        tcp_msg = basestruct.TCPMsg()
        result = cgxiapi.cr_get_currentTCPmsg(self.robotHandle, byref(tcp_msg))
        self._check_result(result, "读取 TCP 偏移")
        offset = list(tcp_msg.tcpOffset)
        if not np.all(np.isfinite(offset)):
            raise RuntimeError("TCP 偏移包含无效数值")
        return tcp_msg

    def get_tcp_offset(self):
        return list(self.get_tcp_msg().tcpOffset)

    def get_current_joints(self):
        return list(self.get_state().jointActualPos)

    def get_current_tcp_pose(self):
        return list(self.get_state().tcpActualPose)

    def tcp_pose_to_flange_pose(self, tcp_pose, tcp_offset):
        flange_pose = [0.0] * 6
        result = cgxiapi.cr_TcpToFlangePose(tcp_pose, tcp_offset, flange_pose)
        self._check_result(result, "TCP 转法兰位姿")
        self.target_tcp = np.asarray(tcp_pose, dtype=float)
        return flange_pose

    def move_to_joint(self, joint_angles, speed=20, acc=20):
        if not np.all(np.isfinite(joint_angles)):
            raise RuntimeError("逆解结果包含无效关节角")
        self.target_joints = np.asarray(joint_angles, dtype=float)
        if not self.task.move_to_joint_pose(joint_angles, speed, acc):
            raise RuntimeError("视觉装配关节运动失败")

    @timed_operation("arrival_wait")
    def wait_arrive(self, verify_tcp=True, verify_joints=True, *,
                    xy_tolerance_mm=None, z_tolerance_mm=None, pose_tolerance_deg=0.5):
        split_axes = xy_tolerance_mm is not None or z_tolerance_mm is not None
        if split_axes and (xy_tolerance_mm is None or z_tolerance_mm is None):
            raise ValueError("XY 和 Z 到位容差须同时指定")
        tolerances = [pose_tolerance_deg] + ([xy_tolerance_mm, z_tolerance_mm] if split_axes else [])
        if not np.isfinite(tolerances).all() or any(value <= 0 for value in tolerances):
            raise ValueError("到位容差必须为有限正数")
        if ((verify_joints and self.target_joints is None)
                or (verify_tcp and self.target_tcp is None)):
            raise RuntimeError("未设置视觉装配运动目标")
        deadline = time.monotonic() + ASSEMBLY_ARRIVAL_TIMEOUT_S
        stable_count = 0
        while time.monotonic() < deadline:
            state = self.get_state()
            tcp = np.asarray(state.tcpActualPose, dtype=float)
            joints = np.asarray(state.jointActualPos, dtype=float)
            reached = not state.robotMoveStatus
            if verify_joints:
                reached = reached and np.max(np.abs(joints - self.target_joints)) <= 0.1
            if verify_tcp:
                angle_error = (tcp[3:] - self.target_tcp[3:] + 180.0) % 360.0 - 180.0
                position_reached = (
                    np.linalg.norm(tcp[:2] - self.target_tcp[:2]) <= xy_tolerance_mm
                    and abs(tcp[2] - self.target_tcp[2]) <= z_tolerance_mm
                ) if split_axes else np.linalg.norm(tcp[:3] - self.target_tcp[:3]) <= 0.5
                reached = (
                    reached
                    and position_reached
                    and np.max(np.abs(angle_error)) <= pose_tolerance_deg
                )
            stable_count = stable_count + 1 if reached else 0
            if stable_count >= 3:
                return
            time.sleep(0.05)
        raise TimeoutError("视觉装配运动到位超时")


class RobotESDPickAssemblyTask:
    """
    @brief 机械臂与电动螺丝刀协同拾取和装配任务类
    @details 控制机械臂和电动螺丝刀协同完成吸取螺丝和装配螺丝操作
    """

    def __init__(self, robot_handle, esd: ElectricScrewdriver, camera_preview=None):
        """
        @brief 构造函数
        @param robot_handle 机械臂句柄
        @param esd 电动螺丝刀实例
        @param camera_preview 已启动的实时预览采集器，供视觉伺服共享相机
        """
        self.robot_handle = robot_handle
        self.esd = esd
        self.camera_preview = camera_preview
        self.screw_hole_diagnostics = None
        self.photo_tcp_pose = None
        self.last_aligned_tcp = None
        self.completed_hole_poses = []
        self._tracking = None
        self.observation_learning = None
        self.telemetry = None  # CLI 注入；直接调用和已有集成默认不启用。

        # 初始化配置
        global push_esd_cfg, place_screw_cfg, release_esd_cfg, pickup_screw_cfg
        pickup_screw_cfg = ESDConfig(DIO_0, robot_handle)    # DO0 控制吸取螺丝
        push_esd_cfg = ESDConfig(DIO_2, robot_handle)        # DO2 控制电批下压
        place_screw_cfg = ESDConfig(DIO_0, robot_handle)     # DO0 控制放置螺丝
        release_esd_cfg = ESDConfig(DIO_2, robot_handle)     # DO2 控制释放收回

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

    def _record_observation(self, event, **values):
        if self.telemetry is not None:
            try:
                self.telemetry.record_observation(event, **values)
            except Exception as error:
                print(f"[可视化] 学习记录失败，控制流程继续: {error}")

    def _sample_feedback(self, target_joints=None):
        """阻塞关节调用结束后取样；仅用于观测，不参与运动判定。"""
        if self.telemetry is None:
            return
        try:
            state = basestruct.RobotStateData()
            result = cgxiapi.cr_get_robotStateData(self.robot_handle, byref(state))
            _AssemblyRobotController._check_result(result, "读取可视化反馈")
            self._record("feedback", tcp=list(state.tcpActualPose),
                         joints=list(state.jointActualPos), target_joints=target_joints)
        except Exception as error:
            self._record("feedback_failed", message=str(error))

    def move_to_joint_pose(self, joint_angles, speed=50, acc=50):
        """
        @brief 控制机械臂运动到指定关节角度
        @param joint_angles 关节角度列表（6 个关节的角度值，单位：度）
        @param speed 运动速度（%）
        @param acc 加速度（%）
        @return True 运动成功；False 运动失败
        """
        if len(joint_angles) != 6:
            print(f"[Error] Joint angles must have 6 values, got {len(joint_angles)}")
            return False

        print(f"[Robot] Moving to joint position: {joint_angles}")
        self._record("joint_target", target_joints=joint_angles)

        # 创建 PointControlPara 结构体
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

        # 调用关节运动 API，使用阻塞模式（isBlock=1）等待运动完成
        isBlock = 1
        with timed_operation("sdk_motion", command="joint", target_joints=list(joint_angles),
                             speed=speed, acceleration=acc):
            res = cgxiapi.cr_move_joint(self.robot_handle, pointControlPara, isBlock)

        if res.value != basestruct.CRresult.sucess:
            print(f"[Error] Joint motion failed! Error code: {res.value}")
            self._record("motion_failed", message=f"joint motion code={res.value}")
            return False

        print(f"[Robot] Joint motion completed successfully.")
        self._sample_feedback(target_joints=joint_angles)
        return True

    def _move_joint_waypoints(self, waypoints, speed, acc):
        """按顺序完成关节路径；任一节点失败就停止后续路径。"""
        for label, joint_angles in waypoints:
            print(f"[Robot] 运动到{label}...")
            self._record("waypoint", message=label)
            if not self.move_to_joint_pose(joint_angles, speed, acc):
                print(f"[Robot] 运动到{label}失败，终止任务。")
                return False
            time.sleep(0.5)
        return True

    def move_to_tcp_pose(self, tcp_pose, speed=50, acc=50):
        """运动到基坐标系 TCP 位姿，经工具偏移转换、逆解及到位检查。"""
        try:
            target_tcp = np.asarray(tcp_pose, dtype=float)
            if target_tcp.shape != (6,) or not np.all(np.isfinite(target_tcp)):
                raise ValueError("TCP 位姿必须为 [x, y, z, Rx, Ry, Rz] 六个有效数值")
            robot = _AssemblyRobotController(self)
            robot.ensure_ready()
            tcp_offset = robot.get_tcp_offset()
            print(f"[Robot] 运动到螺孔正上方 TCP: {target_tcp.tolist()}")
            self._move_assembly_tcp(robot, target_tcp.tolist(), tcp_offset, speed, acc)
            return True
        except Exception as error:
            print(f"[Robot] 螺孔正上方 TCP 运动失败: {error}")
            return False

    def move_to_screw_hole_above(self, joint_angles=SCREW_HOLE_JOINT_ANGLES,
                                speed=50, acc=50,
                                tcp_reference=SCREW_HOLE_TCP_REFERENCE_POSE):
        """直接到达示教确认的关节位置，并记录当前 TCP/法兰反馈用于排查坐标差异。"""
        self.screw_hole_diagnostics = None
        try:
            target_joints = np.asarray(joint_angles, dtype=float)
            if target_joints.shape != (6,) or not np.all(np.isfinite(target_joints)):
                raise ValueError("螺孔上方关节位置必须包含六个有效角度值")
            reference = None
            if tcp_reference is not None:
                reference = np.asarray(tcp_reference, dtype=float)
                if reference.shape != (6,) or not np.all(np.isfinite(reference)):
                    raise ValueError("诊断参考 TCP 位姿必须包含六个有效数值")

            robot = _AssemblyRobotController(self)
            robot.ensure_ready()
            print(f"[Robot] 运动到示教确认的螺孔上方关节位置: {target_joints.tolist()}")
            robot.move_to_joint(target_joints.tolist(), speed, acc)
            # 到位依据示教关节目标，笛卡尔参考坐标仅用于诊断比较。
            robot.wait_arrive(verify_tcp=False)
            state = robot.get_state()
            tcp_msg = robot.get_tcp_msg()
            actual_joints = list(state.jointActualPos)
            actual_tcp = list(state.tcpActualPose)
            diagnostics = {
                "target_joints_deg": target_joints.tolist(),
                "actual_joints_deg": actual_joints,
                "actual_tcp_pose": actual_tcp,
                "tcp_name": bytes(tcp_msg.tcpName).decode("utf-8", errors="replace"),
                "tcp_offset": list(tcp_msg.tcpOffset),
                "reference_tcp_pose": reference.tolist() if reference is not None else None,
            }
            print(f"[定位诊断] 实际关节角（度）: {actual_joints}")
            print(f"[定位诊断] 当前 TCP 名称: {diagnostics['tcp_name']!r}, "
                  f"TCP 偏移（mm、度）: {diagnostics['tcp_offset']}")
            print(f"[定位诊断] 基坐标系当前 TCP 位姿（mm、度）: {actual_tcp}")
            if reference is not None:
                xyz_delta = np.asarray(actual_tcp[:3]) - reference[:3]
                diagnostics["tcp_xyz_minus_reference_mm"] = xyz_delta.tolist()
                print(f"[定位诊断] 实际 TCP XYZ - 参考坐标 XYZ: {xyz_delta.tolist()} mm，"
                      f"距离差={np.linalg.norm(xyz_delta):.3f} mm")

            # 正解只用于诊断，不参与选择目标关节或修正运动；失败时保留已验证的反馈。
            try:
                flange = [0.0] * 6
                result = cgxiapi.cr_kineForward(self.robot_handle, actual_joints, flange)
                robot._check_result(result, "关节正解诊断")
                if not np.all(np.isfinite(flange)):
                    raise RuntimeError("关节正解返回无效法兰位姿")
                diagnostics["flange_pose_from_fk"] = flange
                print(f"[定位诊断] 关节正解法兰位姿（mm、度）: {flange}")
                if reference is not None:
                    flange_delta = np.asarray(flange[:3]) - reference[:3]
                    diagnostics["flange_xyz_minus_reference_mm"] = flange_delta.tolist()
                    print(f"[定位诊断] 法兰 XYZ - 参考坐标 XYZ: {flange_delta.tolist()} mm，"
                          f"距离差={np.linalg.norm(flange_delta):.3f} mm")
            except Exception as error:
                diagnostics["fk_diagnostic_error"] = str(error)
                print(f"[定位诊断] 未取得正解法兰位姿: {error}")

            self.screw_hole_diagnostics = diagnostics
            return True
        except Exception as error:
            print(f"[Robot] 螺孔上方示教关节定位失败: {error}")
            self._record("motion_failed", message=str(error))
            return False

    def _start_xy_learning(self, stage, robot, tcp_offset, tracking, baseline, confidence=None):
        def measure(hint):
            image = ibvs.capture_one_image(prefix="XY_PROBE", autofocus=False)
            if stage == "high":
                hole = tracking.measure(image, target_hint=hint, conf_threshold=confidence)
            else:
                hole = tracking.measure(image, target_hint=hint)
            if hole is None or not tracking.last_measurement_direct or not np.isfinite(hole).all():
                raise RuntimeError("XY 微探针未测到有效的原锁定孔")
            return hole

        return self.observation_learning.start_xy(
            stage, robot, tracking, baseline,
            lambda target: self._move_assembly_tcp(robot, target, tcp_offset, 5, 5), measure)

    def _photo_coarse_align(self, robot, tcp_offset):
        from photo_coarse_control import photo_step
        self._phase("photo_coarse")
        tracking = self._tracking
        min_confidence = 0.0 if tracking is not None else ibvs.CONF_THRESH
        failures = 0
        previous_distance = None
        target_hint = None
        xy = None
        xy_pending = self.observation_learning is not None
        for iteration in range(1, COARSE_MAX_SERVO_ITERATIONS + 1):
            capture_pose = robot.get_current_tcp_pose() if xy is not None or xy_pending else None
            captured_at = time.monotonic()
            image = ibvs.capture_one_image(prefix="PHOTO_COARSE")
            if tracking is not None:
                hole = tracking.measure(image, select_nearest=True, target_hint=target_hint,
                                        recover=True, conf_threshold=PHOTO_TRACK_CONF_THRESH)
            else:
                hole = ibvs.detect_nearest_hole(image) if image else None
            if hole is None:
                if xy is not None:
                    xy.break_pair()
                failures += 1
                record_measurement(image, iteration, "box_center", accepted=False)
                self._record("detection_failed", iteration=iteration)
                if failures >= ASSEMBLY_MAX_DETECTION_FAILURES:
                    reason = "锁定目标连续丢失或关联失败" if tracking is not None else "连续拍照/检测失败"
                    raise RuntimeError(f"拍照高度粗调{reason}，停止运动")
                continue
            failures = 0
            frame = ibvs.read_captured_image(image)
            u, v, confidence = hole
            if (frame is None or frame.shape[:2] != (ibvs.CAM_HEIGHT, ibvs.CAM_WIDTH)
                    or not np.isfinite(hole).all() or not 0 <= u < ibvs.CAM_WIDTH
                    or not 0 <= v < ibvs.CAM_HEIGHT or not min_confidence <= confidence <= 1):
                raise RuntimeError("拍照高度粗调图像或检测无效")
            if xy_pending:
                xy_pending = False
                frame_number = tracking.frame_number if tracking is not None else None
                xy = self._start_xy_learning("high", robot, tcp_offset, tracking, COARSE_J, PHOTO_TRACK_CONF_THRESH)
                if xy is not None and frame_number != tracking.frame_number:
                    continue  # A fresh post-probe frame is required.
            if xy is not None:
                xy.observe(hole, captured_at, capture_pose)
            jacobian = COARSE_J if xy is None else xy.matrix
            context = current_recording()
            if context is not None:
                context.record("control_model", iteration=iteration, feature="box_center",
                               jacobian=jacobian.tolist())
            error = np.array([u-ibvs.cx, v-ibvs.cy])
            distance = float(np.linalg.norm(error))
            record_measurement(image, iteration, "box_center", accepted=True)
            self._record("vision", iteration=iteration, u_px=u, v_px=v,
                         error_u_px=error[0], error_v_px=error[1],
                         error_norm_px=distance, confidence=confidence)
            if previous_distance is not None and distance > previous_distance + max(5.0, .1*previous_distance):
                raise RuntimeError(f"高位误差由 {previous_distance:.2f} 增至 {distance:.2f} px，"
                                   "当前姿态的 COARSE_J 或目标关联不适用，停止运动")
            gain, requested = photo_step(error, jacobian, tolerance=COARSE_ALIGN_TOL_PX,
                minimum=COARSE_GAIN_MIN, maximum=COARSE_GAIN_MAX, scale=COARSE_GAIN_SCALE_PX)
            _, delta = photo_step(error, jacobian, max_step_mm=COARSE_MAX_STEP_MM,
                tolerance=COARSE_ALIGN_TOL_PX, minimum=COARSE_GAIN_MIN,
                maximum=COARSE_GAIN_MAX, scale=COARSE_GAIN_SCALE_PX)
            if distance < COARSE_ALIGN_TOL_PX:
                return robot.get_current_tcp_pose()
            target = robot.get_current_tcp_pose()
            before_xy = np.asarray(target[:2]).copy()
            target[0] += float(delta[0])
            target[1] += float(delta[1])
            length = float(np.linalg.norm(delta))
            self._record("control", iteration=iteration, target_tcp=target,
                requested_dx_mm=requested[0], requested_dy_mm=requested[1], dx_mm=delta[0],dy_mm=delta[1],
                nominal_gain=gain,effective_gain=gain,gain_scale=1.,step_limit_mm=COARSE_MAX_STEP_MM,
                requested_step_mm=float(np.linalg.norm(requested)),selected_step_mm=length,
                step_limited=int(np.linalg.norm(requested)>length),backoff_applied=0)
            print(f"[PhotoCoarse] error={distance:.3f} px gain={gain:.5f} delta={delta.tolist()} mm")
            self._move_assembly_tcp(robot,target,tcp_offset,COARSE_SERVO_SPEED,COARSE_SERVO_ACC)
            actual_xy = np.asarray(robot.get_current_tcp_pose()[:2])
            target_hint = np.asarray([u, v]) + jacobian @ (actual_xy-before_xy)
            previous_distance = distance
            time.sleep(.2)
        raise RuntimeError("拍照高度粗调达到最大轮数")

    def _open_visual_camera(self, camera_index):
        if self.camera_preview is not None:
            if self.camera_preview.camera_index != camera_index:
                raise RuntimeError("预览相机索引与视觉伺服相机索引不一致")
            if not self.camera_preview.isOpened():
                raise RuntimeError("实时预览采集器未运行，无法执行视觉对准")
            ibvs.cap = self.camera_preview
        elif not ibvs.init_camera(cam_index=camera_index):
            raise RuntimeError("视觉装配相机初始化失败")


    def _close_visual_camera(self):
        if ibvs.cap is not None and ibvs.cap is not self.camera_preview:
            ibvs.cap.release()
        ibvs.cap = None


    def coarse_align_at_photo(self, photo_joint_angles=PHOTO_JOINT_ANGLES,
                              camera_index=ASSEMBLY_CAMERA_INDEX, *, observation_only=False):
        """验证拍照点到位，保存退回高度，再用最近空孔进行粗对准。"""
        self.photo_tcp_pose = None
        self.last_aligned_tcp = None
        try:
            validate_photo_config()
            robot = _AssemblyRobotController(self)
            robot.ensure_ready()
            robot.target_joints = np.asarray(photo_joint_angles, dtype=float)
            robot.wait_arrive(verify_tcp=False)
            self.photo_tcp_pose = robot.get_current_tcp_pose()
            if self.photo_tcp_pose[2] <= FINE_APPROACH_Z_MM:
                raise ValueError("拍照高度必须高于第二阶段接近高度 141.24 mm")
            self._open_visual_camera(camera_index)
            manual = False
            if self.observation_learning is not None:
                tcp_offset = robot.get_tcp_offset()
                manual = self.observation_learning.prepare_high(robot, lambda target: self._move_assembly_tcp(
                    robot, target, tcp_offset, 5, 5))
            if observation_only:
                return True
            if not manual:
                print("[对焦] 拍照高度：等待连续自动对焦画面稳定")
                ibvs.trigger_autofocus(force=True, required=True)
            print("\n===== 第一阶段：最近空孔粗对准 =====")
            self._photo_coarse_align(robot, robot.get_tcp_offset())
            return True
        except Exception as error:
            print(f"[IBVS] 第一阶段视觉伺服失败: {error}")
            return False
        finally:
            self._close_visual_camera()


    def approach_fine_alignment(self):
        """粗对准后沿基坐标 Z 一次直线下降，低位到位后再进入视觉交接。"""
        try:
            current_z = _AssemblyRobotController(self).get_current_tcp_pose()[2]
            if current_z < FINE_APPROACH_Z_MM:
                raise ValueError("当前 Z 低于第二阶段接近高度，不能作为下降动作执行")
            return self.move_to_assembly_z(
                FINE_APPROACH_Z_MM, FINE_APPROACH_Z_SPEED, FINE_APPROACH_Z_ACC
            )
        except Exception as error:
            print(f"[IBVS] 第二阶段接近运动失败: {error}")
            return False


    def retract_to_photo_height(self):
        """电批收回后保持实际 XY/姿态，先直线抬升，再允许关节回程。"""
        try:
            if self.photo_tcp_pose is None:
                raise RuntimeError("没有本轮已验证的拍照高度，无法退回")
            current_z = _AssemblyRobotController(self).get_current_tcp_pose()[2]
            if self.photo_tcp_pose[2] < current_z:
                raise ValueError("退回拍照高度会向下移动，终止回程")
            return self.move_to_assembly_z(
                self.photo_tcp_pose[2], RETRACT_Z_SPEED, RETRACT_Z_ACC
            )
        except Exception as error:
            print(f"[Robot] 装配后抬升失败: {error}")
            return False


    def execute_ring_task(self, hole_count=DEFAULT_HOLE_COUNT, **task_options):
        """在同一工件追踪会话中逐孔取料、装配、抬升。"""
        if (not isinstance(hole_count, int) or isinstance(hole_count, bool)
                or not 1 <= hole_count <= ASSEMBLY_HOLE_COUNT):
            print(f"[整圈装配] hole_count 必须是 1 到 {ASSEMBLY_HOLE_COUNT} 的整数")
            return False
        finish_joints = task_options.pop("finish_joint_angles", None)
        if finish_joints is not None:
            try:
                values = np.asarray(finish_joints, dtype=float)
                if values.shape != (6,) or not np.all(np.isfinite(values)):
                    raise ValueError("完成位置必须包含六个有效角度")
            except (TypeError, ValueError) as error:
                print(f"[整圈装配] {error}")
                return False
        photo_joints = task_options.get("photo_joint_angles", PHOTO_JOINT_ANGLES)
        motion_speed = task_options.get("motion_speed", 20)
        motion_acc = task_options.get("motion_acc", 20)
        try:
            tracking = ibvs.HoleTrackingSession(record=self._record)
        except ValueError as error:
            print(f"[整圈装配] {error}")
            return False
        self.completed_hole_poses = []
        self._tracking = tracking
        try:
            if self.telemetry is not None:
                self.telemetry.begin_ring(hole_count)
            for index in range(hole_count):
                if self.telemetry is not None:
                    self.telemetry.hole_index = index + 1
                self._record("hole_start")
                print(f"\n===== 整圈装配：第 {index + 1}/{hole_count} 孔 =====")
                self.last_aligned_tcp = None
                # 每轮内含抬升；中途不执行最终完成点，下一轮重新经三个节点取料。
                if not self.execute_task(finish_joint_angles=None, photo_approach=True, **task_options):
                    print(f"[整圈装配] 第 {index + 1} 孔失败，已完成 {len(self.completed_hole_poses)} 孔")
                    return False
                if self.last_aligned_tcp is None or tracking.target_id is None:
                    print("[整圈装配] 缺少本轮对准位置或锁定孔位，不能计为完成")
                    return False
                hole_id = tracking.target_id
                tracking.complete_target()
                self.completed_hole_poses.append(list(self.last_aligned_tcp))
                self._record("hole_complete", tcp=self.last_aligned_tcp, message=f"hole_id={hole_id}",
                             target_hole_id=hole_id, tracking_session_id=tracking.session_id)
                print(f"[整圈装配] 已完成孔 #{hole_id}，进度 {len(self.completed_hole_poses)}/{hole_count}")
        finally:
            self._tracking = None

        # 最后一孔同样先抬升、回拍照点，再执行可选完成点。
        if not self._move_joint_waypoints([("拍照位置", photo_joints)], motion_speed, motion_acc):
            return False
        if finish_joints is not None:
            if not self.move_to_joint_pose(finish_joints, motion_speed, motion_acc):
                return False
        print(f"[整圈装配] {hole_count} 个空孔的装配流程全部完成")
        return True


    @ibvs.visualize_alignment
    def _servo_align(self, robot, tcp_offset):
        """采用原脚本的图像误差闭环，增加限幅和失败退出条件。"""
        self._phase("servo_align")
        if not getattr(self, "_photo_cycle_active", False):
            ibvs.trigger_autofocus(force=True, required=True)
        controller = ibvs.create_servo_controller(
            max_step_mm=ASSEMBLY_MAX_STEP_MM,
            gain=ASSEMBLY_SERVO_GAIN, max_gain=ASSEMBLY_SERVO_MAX_GAIN,
        )
        jacobian = np.asarray(ibvs.J, dtype=float)
        tracking = self._tracking
        detector = ibvs.SingleHoleDetection(tracking.target_id if tracking is not None else None)
        min_confidence = ibvs.CONF_THRESH

        detection_failures = 0
        target_hint = getattr(self, "_initial_target_hint", None)
        xy = None
        xy_pending = self.observation_learning is not None
        for iteration in range(ASSEMBLY_MAX_SERVO_ITERATIONS):
            self._vision_iteration = iteration + 1
            capture_pose = robot.get_current_tcp_pose() if xy is not None or xy_pending else None
            captured_at = time.monotonic()
            img_path = ibvs.capture_one_image()
            if self.observation_learning is not None:
                hole = detector.measure(img_path, target_hint=target_hint)
            else:
                hole = (ibvs.detect_hole(img_path, target_hint) if target_hint is not None
                        else ibvs.detect_hole(img_path)) if img_path else None
            if hole is None:
                if xy is not None:
                    xy.break_pair()
                controller.detection_lost()
                detection_failures += 1
                record_measurement(img_path, iteration + 1, "box_center", accepted=False)
                self._record("detection_failed", iteration=iteration + 1,
                             message="capture or detection unavailable")
                if detection_failures >= ASSEMBLY_MAX_DETECTION_FAILURES:
                    raise RuntimeError("连续拍照或孔洞检测失败，终止视觉对准")
                time.sleep(0.2)
                continue
            detection_failures = 0

            frame = ibvs.read_captured_image(img_path)
            if frame is None:
                raise RuntimeError("无法读取用于视觉对准的照片")
            height, width = frame.shape[:2]
            if (width, height) != (ibvs.CAM_WIDTH, ibvs.CAM_HEIGHT):
                raise RuntimeError(
                    f"相机实际分辨率 {width}×{height} 与 IBVS 配置 "
                    f"{ibvs.CAM_WIDTH}×{ibvs.CAM_HEIGHT} 不一致"
                )
            u, v, conf = hole
            if (not np.all(np.isfinite([u, v, conf]))
                    or not (0 <= u < width and 0 <= v < height)
                    or not min_confidence <= conf <= 1):
                raise RuntimeError("孔洞检测返回了无效坐标或置信度")

            if xy_pending:
                xy_pending = False
                frame_number = detector.frame_number
                xy = self._start_xy_learning("low", robot, tcp_offset, detector, jacobian)
                if xy is not None and frame_number != detector.frame_number:
                    continue
            if xy is not None:
                xy.observe(hole, captured_at, capture_pose)
                if xy.learner.cfg.mode == "online":
                    jacobian = xy.matrix
                    controller.set_jacobian(jacobian)
            error = np.array([u - width / 2.0, v - height / 2.0])
            context = current_recording()
            if context is not None:
                context.record("control_model", iteration=iteration + 1, feature="box_center",
                               jacobian=jacobian.tolist())
            error_norm = float(np.linalg.norm(error))
            record_measurement(img_path, iteration + 1, "box_center", accepted=True)
            ibvs.record_alignment("coarse_measurement", iteration=iteration+1,
                center=[u, v], error_px=error_norm, confidence=conf,
                target_uv=[width/2., height/2.])
            print(f"[IBVS {iteration + 1}] u={u:.1f}, v={v:.1f}, "
                  f"conf={conf:.3f}, error={error_norm:.2f} px")
            self._record("vision", iteration=iteration + 1, u_px=u, v_px=v,
                         confidence=conf, error_u_px=float(error[0]),
                         error_v_px=float(error[1]), error_norm_px=error_norm)
            if error_norm < ibvs.ALIGN_TOL_PX:
                if ibvs.FINE_ENABLED:
                    return ibvs.fine_align(robot, tcp_offset, hole,
                        move=lambda tcp: self._move_assembly_tcp(
                            robot, tcp, tcp_offset, arrival_settings=ibvs.FINE_SETTINGS),
                        tracking=tracking)
                aligned_tcp = robot.get_current_tcp_pose()
                print(f"[IBVS] 已对准中心，对准时 TCP: {aligned_tcp}")
                return aligned_tcp

            step = controller.step(error)
            ibvs.record_alignment("coarse_control", iteration=iteration+1, **step.telemetry())
            delta = step.selected
            print(f"[IBVS] 伺服微调: gain={step.effective_gain:.4f}, "
                  f"limit={step.step_limit_mm:.3f} mm, dx={delta[0]:.3f}, dy={delta[1]:.3f} mm")
            target_tcp = robot.get_current_tcp_pose()
            before_xy = np.asarray(target_tcp[:2], dtype=float).copy()
            target_tcp[0] += float(delta[0])
            target_tcp[1] += float(delta[1])
            self._record("control", iteration=iteration + 1,
                         target_tcp=target_tcp, **step.telemetry())
            self._move_assembly_tcp(robot, target_tcp, tcp_offset)
            if ibvs.FINE_ENABLED or tracking is not None:
                actual_xy = np.asarray(robot.get_current_tcp_pose()[:2], dtype=float)
                target_hint = np.array([u, v]) + jacobian @ (actual_xy - before_xy)
            time.sleep(0.2)

        raise RuntimeError("视觉对准达到最大迭代次数，终止装配")

    @staticmethod
    def _move_assembly_tcp(robot, target_tcp, tcp_offset,
                           speed=ASSEMBLY_SERVO_SPEED, acc=ASSEMBLY_SERVO_ACC, *, arrival_settings=None):
        if len(target_tcp) != 6 or not np.all(np.isfinite(target_tcp)):
            raise ValueError("装配目标 TCP 必须是六个有效数值")
        robot.task._record("tcp_target", target_tcp=target_tcp)
        target_flange = robot.tcp_pose_to_flange_pose(target_tcp, tcp_offset)
        target_joints = robot.inverse_kinematics_by_flange_pose(
            target_flange, robot.get_current_joints()
        )
        robot.move_to_joint(target_joints, speed, acc)
        if arrival_settings is None:
            robot.wait_arrive()
        else:
            robot.wait_arrive(xy_tolerance_mm=arrival_settings.arrival_tolerance_mm,
                             z_tolerance_mm=arrival_settings.z_tolerance_mm,
                             pose_tolerance_deg=arrival_settings.pose_tolerance_deg)

    def move_to_assembly_z(self, target_z=ASSEMBLY_TARGET_Z_MM,
                           speed=ASSEMBLY_Z_SPEED, acc=ASSEMBLY_Z_ACC):
        """偏移完成后，保持实际 TCP 的 X/Y 和姿态，沿基坐标 Z 低速直线运动。"""
        try:
            self._phase("assembly_z")
            if not np.isfinite(target_z):
                raise ValueError("装配目标 Z 必须是有效的毫米坐标")
            robot = _AssemblyRobotController(self)
            robot.ensure_ready()
            current_tcp = robot.get_current_tcp_pose()
            target_tcp = list(current_tcp)
            target_tcp[2] = float(target_z)
            tcp_offset = robot.get_tcp_offset()

            parameters = basestruct.PointControlPara()
            parameters.pose = tuple(target_tcp)
            parameters.jointpos = tuple(robot.get_current_joints())
            parameters.tcpOffset = tuple(tcp_offset)
            parameters.tcpID = -1
            parameters.coordinateType = basestruct.CoordinateType.baseCoordinate
            parameters.coordinatePose = (0, 0, 0, 0, 0, 0)
            parameters.speed = (speed,) * 6
            parameters.acc = (acc,) * 6
            parameters.jerk = (0, 0, 0, 0, 0, 0)
            parameters.pointTransType = basestruct.PointTransType.pointTransStop
            parameters.pointTransRadius = 0
            parameters.poseTranType = basestruct.PoseTranType.poseTranMoveToTargetPose
            parameters.motiontriggerMode = basestruct.MotiontriggerMode.MovetriggerbyOnlyRpc

            print(f"[Robot] 保持 X/Y 和姿态不变，Z 从 {current_tcp[2]:.3f} mm "
                  f"移动到 {target_z:.3f} mm，SPEED={speed}, ACC={acc}")
            self._record("tcp_target", target_tcp=target_tcp)
            # pose 是当前工具 TCP 的基坐标位姿，配合实际 tcpOffset 下发直线运动。
            with timed_operation("sdk_motion", command="line", target_tcp=target_tcp,
                                 speed=speed, acceleration=acc):
                result = cgxiapi.cr_move_line(self.robot_handle, parameters, 1)
            robot._check_result(result, "装配 Z 轴直线运动")
            robot.target_tcp = np.asarray(target_tcp, dtype=float)
            # 直线指令没有预先求解的目标关节，以 TCP 位姿及停止状态确认到位。
            robot.wait_arrive(verify_joints=False)
            print(f"[Robot] 装配 Z 轴运动完成，当前 TCP: {robot.get_current_tcp_pose()}")
            return True
        except Exception as error:
            print(f"[Robot] 装配 Z 轴运动失败: {error}")
            self._record("motion_failed", message=str(error))
            return False

    def move_to_assembly_position(self, assembly_offset=None,
                                  camera_index=ASSEMBLY_CAMERA_INDEX):
        """先视觉对准，再叠加基坐标系 XYZ 偏移（mm），保持 TCP 姿态。"""
        try:
            if assembly_offset is None:
                assembly_offset = (ibvs.OFFSET_X, ibvs.OFFSET_Y, ibvs.OFFSET_Z)
            offset = np.asarray(assembly_offset, dtype=float)
            if offset.shape != (3,) or not np.all(np.isfinite(offset)):
                raise ValueError("assembly_offset 必须是三个有效的毫米偏移量")

            robot = _AssemblyRobotController(self)
            robot.ensure_ready()
            if self.camera_preview is not None:
                if self.camera_preview.camera_index != camera_index:
                    raise RuntimeError("预览相机索引与视觉伺服相机索引不一致")
                if not self.camera_preview.isOpened():
                    raise RuntimeError("实时预览采集器未运行，无法执行视觉对准")
                ibvs.cap = self.camera_preview
            elif not ibvs.init_camera(cam_index=camera_index):
                raise RuntimeError("视觉装配相机初始化失败")
            tcp_offset = robot.get_tcp_offset()

            print("\n===== 阶段1：视觉伺服对准 =====")
            self.last_aligned_tcp = None
            # Reacquire at the new height; never carry high-view pixels across Z.
            self._initial_target_hint = None
            if getattr(self, "_photo_cycle_active", False):
                tracking = self._tracking
                manual = False
                if self.observation_learning is not None:
                    self._phase("low_focus")
                    with TemporaryDirectory(prefix="assembly-focus-") as directory:
                        detector = ibvs.SingleHoleDetection(tracking.target_id if tracking is not None else None)
                        manual = self.observation_learning.prepare_low(robot, detector, directory)
                if not manual:
                    print("[对焦] 下降到位：HANDOFF 拍照前等待连续自动对焦画面稳定")
                if tracking is not None:
                    self._phase("handoff")
                attempts = ASSEMBLY_MAX_DETECTION_FAILURES if tracking is not None else 1
                seed = None
                for attempt in range(attempts):
                    image = ibvs.capture_one_image(prefix="HANDOFF", autofocus=attempt == 0 and not manual)
                    if image:
                        seed = ibvs.detect_hole(image)
                    if seed is not None:
                        break
                if seed is None:
                    raise RuntimeError("下降后无法重新确认目标孔")
                self._initial_target_hint = np.asarray(seed[:2])
            aligned_tcp = self._servo_align(robot, tcp_offset)
            for completed in self.completed_hole_poses:
                if np.linalg.norm(np.asarray(aligned_tcp[:2])-completed[:2]) <= ASSEMBLY_DUPLICATE_TOL_MM:
                    raise RuntimeError("与已完成孔重复，禁止装配偏移")
            self.last_aligned_tcp = list(aligned_tcp)
            ibvs.capture_detection_image(prefix="ALIGN")

            print("\n===== 阶段2：从对准位置偏移到装配位置 =====")
            self._phase("assembly_offset")
            target_tcp = list(aligned_tcp)
            target_tcp[:3] = (np.asarray(aligned_tcp[:3]) + offset).tolist()
            print(f"[IBVS] 基坐标系偏移: {offset.tolist()} mm，目标 TCP: {target_tcp}")
            self._move_assembly_tcp(robot, target_tcp, tcp_offset)
            ibvs.capture_detection_image(prefix="OFFSET")
            print(f"[IBVS] 已到达装配位置，当前 TCP: {robot.get_current_tcp_pose()}")
            return True
        except Exception as error:
            print(f"[IBVS] 视觉对准或装配偏移失败: {error}")
            self._record("visual_failed", message=str(error))
            return False
        finally:
            if ibvs.cap is not None and ibvs.cap is not self.camera_preview:
                ibvs.cap.release()
            ibvs.cap = None

    def pickup_screw(self):
        """
        @brief 吸取螺丝
        @details 通过将数字输出设置为 TRUE，驱动真空吸嘴吸取螺丝
        @return True 吸取成功；False 吸取失败
        """
        if pickup_screw_cfg is None:
            print("[IO] pickup_screw_cfg is not initialized.")
            return False

        val = 1  # TRUE，表示吸合
        print(f"[IO] Picking up screw (DO{pickup_screw_cfg.dio_index} = TRUE) ...")

        res = cgxiapi.cr_set_configDigitalOut(pickup_screw_cfg.robot_handle, pickup_screw_cfg.dio_index, val)

        if res.value != basestruct.CRresult.sucess:
            print(f"[IO] Failed to pick up screw! Error code: {res.value}")
            return False

        print("[IO] Screw picked up successfully.")
        return True

    def push_esd(self):
        """
        @brief 电批下压推进螺丝动作
        @return True 执行成功；False 执行失败
        """
        if push_esd_cfg is None:
            print("[IO] push_esd_cfg is not initialized.")
            return False

        val = 1  # TRUE，表示下压推进
        print(f"[IO] Pushing ESD down (DO{push_esd_cfg.dio_index} = TRUE) ...")

        res = cgxiapi.cr_set_configDigitalOut(push_esd_cfg.robot_handle, push_esd_cfg.dio_index, val)

        if res.value != basestruct.CRresult.sucess:
            print("[IO] 电批下压推进螺丝动作执行失败！")
            return False
        else:
            print("[IO] 电批下压推进螺丝动作执行成功！")
            return True

    def place_screw(self):
        """
        @brief 放置螺丝
        @return True 放置成功；False 放置失败
        """
        if place_screw_cfg is None:
            print("[IO] place_screw_cfg is not initialized.")
            return False

        val = 0  # FALSE，表示放置
        print(f"[IO] Placing screw (DO{place_screw_cfg.dio_index} = FALSE) ...")

        res = cgxiapi.cr_set_configDigitalOut(place_screw_cfg.robot_handle, place_screw_cfg.dio_index, val)

        if res.value != basestruct.CRresult.sucess:
            print("[IO] 放置螺丝失败！")
            return False
        else:
            print("[IO] 放置螺丝成功！")
            return True

    def release_esd(self):
        """
        @brief 释放电批头收回动作
        @return True 释放成功；False 释放失败
        """
        if release_esd_cfg is None:
            print("[IO] release_esd_cfg is not initialized.")
            return False

        val = 0  # FALSE，表示收回释放
        print(f"[IO] Releasing ESD head (DO{release_esd_cfg.dio_index} = FALSE) ...")

        res = cgxiapi.cr_set_configDigitalOut(release_esd_cfg.robot_handle, release_esd_cfg.dio_index, val)

        if res.value != basestruct.CRresult.sucess:
            print("[IO] 释放电批头收回动作执行失败！")
            return False
        else:
            print("[IO] 释放电批头收回动作执行成功！")
            return True

    def start_tightening(self):
        """
        @brief 启动电动螺丝刀拧紧
        @return True 启动成功；False 启动失败
        """
        print("[ESD] Starting tightening operation...")

        if not self.esd.startTightening():
            print("[ESD] Failed to start tightening!")
            return False

        print("[ESD] Tightening started.")
        return True

    def stop_tightening(self):
        """
        @brief 停止电动螺丝刀拧紧
        @return True 停止成功；False 停止失败
        """
        print("[ESD] Stopping tightening operation...")

        if not self.esd.stopTightening():
            print("[ESD] Failed to stop tightening!")
            return False

        print("[ESD] Tightening stopped.")
        return True

    def spin_screwdriver_after_pickup(self):
        """仅控制批头原地正转和停止，不操作下压 IO 或移动机械臂。"""
        if not self.esd.isConnected():
            print("[Step 5.1] 未连接电批，终止回程。")
            return False

        try:
            if not self.start_tightening():
                print("[Step 5.1] 批头旋转启动失败，终止回程。")
                return False
            print(f"[Step 5.1] 批头原地正转 {ESD_PICKUP_SPIN_DURATION_S:g} 秒（仅旋转，不发送下压指令）...")
            time.sleep(ESD_PICKUP_SPIN_DURATION_S)
        finally:
            # 等待中途异常或按 Ctrl+C 时也尝试停止批头。
            stopped = self.stop_tightening()
            if not stopped:
                print("[Step 5.1] 批头停止失败，终止回程。")

        return stopped

    def execute_task(self,
                     approach_pickup_joint_angles=APPROACH_PICKUP_JOINT_ANGLES,
                     pickup_joint_angles=PICKUP_JOINT_ANGLES,
                     approach_assembly_joint_angles=None,
                     assembly_joint_angles=None,
                     finish_joint_angles=None,
                     wait_after_pickup=5,
                     motion_speed=20,
                     motion_acc=20,
                     assembly_offset=None,
                     camera_index=ASSEMBLY_CAMERA_INDEX,
                     photo_joint_angles=PHOTO_JOINT_ANGLES,
                     intermediate_joint_angles=INTERMEDIATE_JOINT_ANGLES,
                     screw_hole_tcp_pose=SCREW_HOLE_TCP_REFERENCE_POSE,
                     screw_hole_joint_angles=SCREW_HOLE_JOINT_ANGLES,
                     tightening_duration_s=ESD_TIGHTENING_DURATION_S, photo_approach=False):
        """
        @brief 执行完整的拾取和装配螺丝任务
        @param approach_pickup_joint_angles 接近吸取螺丝位置的关节角度（准备位置）
        @param pickup_joint_angles 吸取螺丝位置的关节角度
        @param approach_assembly_joint_angles 兼容旧调用保留，现改为回程节点和螺孔上方示教关节位置
        @param assembly_joint_angles 兼容旧调用保留，装配位置现在由视觉对准和偏移确定
        @param finish_joint_angles 完成后运动到的关节角度（可选）
        @param wait_after_pickup 吸取后等待时间（秒）
        @param motion_speed 运动速度（%）
        @param motion_acc 加速度（%）
        @param assembly_offset 对准后基坐标系 (dx, dy, dz) 偏移（mm），默认取 IBVS 脚本配置
        @param camera_index USB 相机索引
        @param photo_joint_angles 拍照位置关节角度
        @param intermediate_joint_angles 按节点 1、2、3 顺序配置的关节角度，回程逆序执行
        @param screw_hole_tcp_pose 笛卡尔位姿仅作到位诊断参考，设为 None 可关闭比较
        @param screw_hole_joint_angles 螺孔正上方示教确认的关节位置，单位度
        @param tightening_duration_s 持续拧紧时间（秒），必须大于 0，支持小数
        @return True 任务成功；False 任务失败
        """
        print("\n" + "="*60)
        self._photo_cycle_active = photo_approach
        print("  Robot & ESD Pick & Assembly Task")
        print("="*60)

        # 在运动前检查整条路径配置，避免走到一半才发现节点数据无效。
        try:
            intermediate_joint_angles = tuple(intermediate_joint_angles)
            if len(intermediate_joint_angles) != 3:
                raise ValueError("必须按顺序配置中间节点 1、2、3")
            poses = (photo_joint_angles, *intermediate_joint_angles,
                     approach_pickup_joint_angles, pickup_joint_angles, screw_hole_joint_angles)
            if screw_hole_tcp_pose is not None:
                poses += (screw_hole_tcp_pose,)
            for pose in poses:
                values = np.asarray(pose, dtype=float)
                if values.shape != (6,) or not np.all(np.isfinite(values)):
                    raise ValueError("每个路径位置必须包含六个有效数值")
            if not np.isfinite(wait_after_pickup) or wait_after_pickup < 0:
                raise ValueError("吸取后等待时间必须是非负数")
            tightening_duration_s = float(tightening_duration_s)
            if not np.isfinite(tightening_duration_s) or tightening_duration_s <= 0:
                raise ValueError("电批拧紧时间必须是大于 0 的有限数值（秒）")
        except (TypeError, ValueError) as error:
            print(f"[Robot] 路径配置错误: {error}")
            return False

        # ========== 步骤 1：拍照位置 -> 节点 1/2/3 -> 吸螺丝准备位置 ==========
        print("\n[Step 1] 从拍照位置经中间节点 1、2、3 前往吸螺丝准备位置...")
        self._phase("outbound")
        outbound_waypoints = [
            ("拍照位置", photo_joint_angles),
            *((f"中间节点 {index}", joints)
              for index, joints in enumerate(intermediate_joint_angles, start=1)),
            ("吸螺丝准备位置", approach_pickup_joint_angles),
        ]
        if not self._move_joint_waypoints(outbound_waypoints, motion_speed, motion_acc):
            return False

        # ========== 步骤 2：以低速从准备位置运动到吸螺丝位置 ==========
        print("\n[Step 2] Moving to screw pickup position...")
        self._phase("pickup")
        if not self.move_to_joint_pose(pickup_joint_angles, speed=5, acc=5):
            print("[Step 2] Failed to move to pickup position. Aborting.")
            return False

        time.sleep(0.5)

        # ========== 步骤 3：吸取螺丝 ==========
        print("\n[Step 3] Executing screw pickup operation...")
        if not self.pickup_screw():
            print("[Step 3] Screw pickup failed. Aborting.")
            return False

        # ========== 步骤 4：等待 ==========
        print(f"\n[Step 4] Waiting for {wait_after_pickup} seconds...")
        time.sleep(wait_after_pickup)

        # ========== 步骤 5：运动到吸螺丝准备位置 ==========
        print("\n[Step 5] Moving to approach screw pickup position...")
        if not self.move_to_joint_pose(approach_pickup_joint_angles, speed=5, acc=5):
            print("[Step 5] Failed to move to approach pickup position. Aborting.")
            return False

        time.sleep(0.5)

        # ========== 步骤 5.1：仅原地旋转批头，不下压，停止后再回程 ==========
        self._phase("pickup_spin")
        if not self.spin_screwdriver_after_pickup():
            return False

        # ========== 步骤 6：节点 3/2/1 -> 拍照位置 -> 螺孔正上方 ==========
        print("\n[Step 6] 经中间节点 3、2、1 返回拍照位置，再运动到螺孔正上方...")
        self._phase("return_route")
        return_waypoints = [
            (f"中间节点 {index}", intermediate_joint_angles[index - 1])
            for index in (3, 2, 1)
        ]
        return_waypoints.append(("拍照位置", photo_joint_angles))
        if not self._move_joint_waypoints(return_waypoints, motion_speed, motion_acc):
            return False
        if photo_approach:
            if not self.coarse_align_at_photo(photo_joint_angles, camera_index):
                return False
            self._phase("fine_approach")
            if not self.approach_fine_alignment():
                return False
            print("[Step 6] 下降已到位，开始第二阶段视觉伺服...")
        else:
            self._phase("screw_hole_above")
            if not self.move_to_screw_hole_above(
                    screw_hole_joint_angles, motion_speed, motion_acc,
                    tcp_reference=screw_hole_tcp_pose):
                print("[Step 6] 运动到螺孔正上方失败，终止后续视觉对准和装配。")
                return False
            time.sleep(0.5)

        # ========== 步骤 7：视觉伺服对准 + 从对准位置偏移 ==========
        print("\n[Step 7] 视觉伺服对准，然后从对准位置偏移到装配位置...")
        if not self.move_to_assembly_position(assembly_offset, camera_index):
            print("[Step 7] 视觉定位失败，终止后续装配动作。")
            return False

        print("\n[Step 7] 偏移完成，保持其他坐标不变，低速调整装配 Z 坐标...")
        if not self.move_to_assembly_z():
            print("[Step 7] 装配 Z 轴运动失败，终止后续装配动作。")
            return False

        print("\n[Step 7] 已到达装配 Z 位置，等待 15 秒后执行电批下压...")
        time.sleep(15)

        # ========== 步骤 8：电批下压推进螺丝 ==========
        print("\n[Step 8] Executing ESD push down operation...")
        self._phase("tightening")
        if not self.push_esd():
            print("[Step 8] ESD push down failed. Aborting.")
            return False

        # ========== 步骤 9：等待 4 秒 ==========
        print("\n[Step 9] Waiting for 4 seconds...")
        for i in range(4):
            print(f"[Step 9] Waiting... {4 - i} seconds remaining")
            time.sleep(1)

        # ========== 步骤 10：放置螺丝 ==========
        print("\n[Step 10] Executing screw placement...")
        if not self.place_screw():
            print("[Step 10] Screw placement failed.")
            if photo_approach:
                return False

        # ========== 步骤 11：启动电批拧紧 ==========
        print("\n[Step 11] Starting ESD tightening...")
        if self.esd.isConnected():
            try:
                if not self.start_tightening():
                    print("[Step 11] Failed to start tightening. Aborting.")
                    return False

                # ========== 步骤 12：按配置控制持续拧紧时间 ==========
                print(f"\n[Step 12] 持续拧紧 {tightening_duration_s:g} 秒...")
                remaining = tightening_duration_s
                while remaining > 0:
                    print(f"[Step 12] 拧紧剩余 {remaining:g} 秒")
                    interval = min(1.0, remaining)
                    time.sleep(interval)
                    remaining -= interval
            finally:
                # ========== 步骤 13：正常结束或中途异常均尝试停止拧紧 ==========
                print("\n[Step 13] Stopping tightening...")
                stopped = self.stop_tightening()
                if not stopped:
                    print("[Step 13] Failed to stop tightening. Aborting.")

            if not stopped:
                return False
        else:
            print("[Step 11] 未连接电批！")
            return False

        # ========== 步骤 14：等待 1 秒 ==========
        print("\n[Step 14] Waiting for 1 second...")
        time.sleep(1)

        # ========== 步骤 15：释放电批头收回 ==========
        print("\n[Step 15] Executing ESD release operation...")
        self._phase("release")
        if not self.release_esd():
            print("[Step 15] ESD release failed.")
            if photo_approach:
                return False

        # ========== 步骤 16：等待 2 秒 ==========
        print("\n[Step 16] Waiting for 2 seconds...")
        time.sleep(2)

        if photo_approach:
            self._phase("retract")
            if not self.retract_to_photo_height():
                return False

        # ========== 步骤 17：运动到完成位置（可选） ==========
        if finish_joint_angles:
            print("\n[Step 17] Moving to finish position...")
            self._phase("finish")
            if not self.move_to_joint_pose(finish_joint_angles, motion_speed, motion_acc):
                print("[Step 17] Failed to move to finish position.")

        print("\n" + "="*60)
        print("  Task Completed Successfully!")
        print("="*60 + "\n")

        return True


def connect_robot(ip, port, password):
    """
    @brief 连接机械臂
    @param ip 机械臂 IP 地址
    @param port 机械臂端口
    @param password 机械臂密码
    @return 机械臂句柄，失败返回 None
    """
    print(f"[Robot] Connecting to robot at {ip}:{port} ...")

    robot_handle = 1
    re = cgxiapi.cr_create_robot(robot_handle, ip, port, password)

    if re[0].value != basestruct.CRresult.sucess:
        print(f"[Robot] Connection failed! Error code: {re[0].value}")
        return None

    robot_handle = re[1].value
    print(f"[Robot] Connected successfully. Handle: {robot_handle}")

    # 机械臂上电
    print("[Robot] Powering on...")
    cgxiapi.cr_poweron(robot_handle)
    time.sleep(2)

    # 机械臂使能
    print("[Robot] Enabling...")
    cgxiapi.cr_enable(robot_handle)
    time.sleep(1)

    print("[Robot] Robot is ready.")
    return robot_handle


def connect_esd(ip, port=23):
    """
    @brief 连接电动螺丝刀
    @param ip 电动螺丝刀 IP 地址
    @param port 电动螺丝刀端口（默认 23
    @return ElectricScrewdriver 实例，失败返回 None
    """
    print(f"[ESD] Connecting to electric screwdriver at {ip}:{port} ...")

    esd = ElectricScrewdriver()

    if not esd.connectToScrewdriver(ip, port):
        print("[ESD] Connection failed!")
        return None

    print("[ESD] Connected successfully.")

    # 切换到通信控制模式
    print("[ESD] Setting control mode to COMM...")
    if not esd.setCtrlMode():
        print("[ESD] Failed to set control mode!")
        esd.disconnectFromScrewdriver()
        return None

    print("[ESD] Control mode set to COMM.")
    return esd


def disconnect_robot(robot_handle):
    """
    @brief 断开机械臂连接
    @param robot_handle 机械臂句柄
    """
    if robot_handle:
        # print("\n[Robot Cleanup] Disabling robot...")
        # cgxiapi.cr_disable(robot_handle)
        # time.sleep(1)

        # print("[Robot Cleanup] Powering off robot...")
        # cgxiapi.cr_poweroff(robot_handle)

        print("[Robot Cleanup] Destroying robot handle...")
        cgxiapi.cr_destroy_robot(robot_handle)

        print("[Robot Cleanup] Robot disconnected.")


def disconnect_esd(esd):
    """
    @brief 断开电动螺丝刀连接
    @param esd ElectricScrewdriver 实例
    """
    if esd:
        print("\n[ESD Cleanup] Disconnecting screwdriver...")
        esd.disconnectFromScrewdriver()
        print("[ESD Cleanup] Screwdriver disconnected.")


def main(telemetry=None, *, task_options=None, observation_config=None):
    """
    @brief 程序入口
    @details 连接机械臂和电动螺丝刀，执行拾取和装配螺丝任务
    """
    # ========== 连接参数 ==========
    robot_ip = os.environ["IBVS_ROBOT_IP"]     # 机械臂 IP 地址
    robot_port = 2323             # 机械臂端口
    robot_password = os.environ["IBVS_ROBOT_PASSWORD"]        # 机械臂密码

    esd_ip = os.environ["IBVS_ESD_IP"]      # 电动螺丝刀 IP 地址
    esd_port = 23                # 电动螺丝刀端口（Modbus TCP）

    options = {
        "hole_count": RUN_HOLE_COUNT,
        "photo_joint_angles": PHOTO_JOINT_ANGLES,
        "intermediate_joint_angles": INTERMEDIATE_JOINT_ANGLES,
        "approach_pickup_joint_angles": APPROACH_PICKUP_JOINT_ANGLES,
        "pickup_joint_angles": PICKUP_JOINT_ANGLES,
        "screw_hole_joint_angles": SCREW_HOLE_JOINT_ANGLES,
        "screw_hole_tcp_pose": SCREW_HOLE_TCP_REFERENCE_POSE,
        "assembly_offset": ASSEMBLY_OFFSET_MM,
        "camera_index": ASSEMBLY_CAMERA_INDEX,
        "finish_joint_angles": FINISH_JOINT_ANGLES,
        "motion_speed": 50,
        "motion_acc": 50,
        "wait_after_pickup": 2,
        "tightening_duration_s": ESD_TIGHTENING_DURATION_S,
    }
    if task_options is not None:
        options.update(task_options)
    if telemetry is not None:
        telemetry.record_experiment("task_configuration", options=options)
    print("\n" + "="*60)
    print("  Robot & ESD Cooperation - Pick & Assembly Screw")
    print("="*60)

    # ========== 连接设备 ==========
    robot_handle = None
    esd = None
    camera_preview = CameraPreview(options["camera_index"])

    try:
        if observation_config is not None and options["camera_index"] != observation_config.camera_index:
            raise ValueError("任务相机索引与观察标定不一致")
        # 启动预览及唯一相机采集线程，整个装配过程持续刷新画面。
        if not camera_preview.start():
            return -1

        # 连接机械臂
        robot_handle = connect_robot(robot_ip, robot_port, robot_password)
        if robot_handle is None:
            print("\n[Error] Failed to connect to robot. Exiting.")
            return -1

        observation_only = observation_config is not None and observation_config.observation_only
        if not observation_only:
            esd = connect_esd(esd_ip, esd_port)
            if esd is None:
                print("\n[Error] Failed to connect to electric screwdriver. Exiting.")
                return -1

        # ========== 创建任务管理器 ==========
        task_manager = RobotESDPickAssemblyTask(robot_handle, esd, camera_preview=camera_preview)
        task_manager.telemetry = telemetry
        if observation_config is not None:
            from assembly_learning.runtime import ObservationLearning

            task_manager.observation_learning = ObservationLearning(
                observation_config, camera_preview, ibvs.YOLO_API_URL, task_manager._record_observation,
                autofocus=lambda: ibvs.trigger_autofocus(force=True, required=True))

        # ========== 执行任务 ==========
        if observation_only:
            photo_joints = options["photo_joint_angles"]
            observer = _AssemblyRobotController(task_manager)
            observer.ensure_ready()
            task_manager.observation_learning.check_tool(observer)
            success = (task_manager.move_to_joint_pose(photo_joints, speed=5, acc=5)
                       and task_manager.coarse_align_at_photo(
                           photo_joints, options["camera_index"], observation_only=True))
        else:
            success = task_manager.execute_ring_task(**options)

        if success:
            print("\n[Success] Task completed successfully!")
            return 0
        else:
            print("\n[Error] Task failed!")
            return -1

    except Exception as e:
        print(f"\n[Error] Unexpected error: {e}")
        if telemetry is not None:
            telemetry.record("task_failed", message=str(e))
        return -1

    finally:
        # ========== 断开连接 ==========
        try:
            disconnect_esd(esd)
        finally:
            try:
                disconnect_robot(robot_handle)
            finally:
                camera_preview.release()
        print("\n资源已释放，程序结束；任务结果以上述 Success/Error 为准。")


def add_task_arguments(parser):
    ibvs.configure_alignment(parser=parser)
    parser.add_argument("--hole-count", type=int, choices=range(1, ASSEMBLY_HOLE_COUNT + 1), default=DEFAULT_HOLE_COUNT)
    parser.add_argument("--observation-config", type=Path, help="兼容的公共模块 JSON，搜焦和 XY 可省略")
    parser.add_argument("--focus-config", type=Path, help="搜焦模块 JSON，可只提供搜索参数和初始焦距")
    parser.add_argument("--xy-config", type=Path, help="XY 学习模块 JSON，可分别配置高低位初始化")
    parser.add_argument("--level-config", type=Path, help="调平模块的实测几何标定 JSON")
    parser.add_argument("--focus-learning", action="store_true", help="高低位像素域搜焦，可独立启用")
    parser.add_argument("--level-mode", choices=("off", "measure", "active"), default="off",
                        help="关闭、只测高位倾角或在观察模式中主动调平")
    parser.add_argument("--xy-learning", choices=("fixed", "shadow", "online"), default="fixed",
                        help="固定矩阵、影子辨识或在线使用分阶段学习矩阵")
    parser.add_argument("--observation-only", action="store_true", help="在示教高位运行相机学习和调平")


def configure_task(args):
    global RUN_HOLE_COUNT
    ibvs.configure_alignment(args)
    RUN_HOLE_COUNT = args.hole_count


def validate_photo_config():
    for value in (COARSE_MAX_SERVO_ITERATIONS,):
        if not isinstance(value,int) or isinstance(value,bool) or value <= 0:
            raise ValueError("photo-stage iteration limits must be positive integers")
    if not np.isfinite([FINE_APPROACH_Z_MM,COARSE_SERVO_SPEED,COARSE_SERVO_ACC]).all():
        raise ValueError("photo-stage settings must be finite")
    if not 0 < COARSE_SERVO_SPEED <= 100 or not 0 < COARSE_SERVO_ACC <= 100:
        raise ValueError("photo-stage speed and acceleration must be in (0,100]")
    from photo_coarse_control import photo_step
    photo_step([0,0],COARSE_J,max_step_mm=COARSE_MAX_STEP_MM,tolerance=COARSE_ALIGN_TOL_PX,
               minimum=COARSE_GAIN_MIN,maximum=COARSE_GAIN_MAX,scale=COARSE_GAIN_SCALE_PX)


def task_control_config(mode):
    validate_photo_config()
    low_view = ibvs.configure_servo(mode, ASSEMBLY_MAX_STEP_MM,
                                   gain=ASSEMBLY_SERVO_GAIN, max_gain=ASSEMBLY_SERVO_MAX_GAIN)
    return {**low_view, "hole_count":RUN_HOLE_COUNT, "yolo_api_url":ibvs.YOLO_API_URL,
        "photo_coarse": {"jacobian":COARSE_J.tolist(),"gain_min":COARSE_GAIN_MIN,
            "gain_max":COARSE_GAIN_MAX,"scale_px":COARSE_GAIN_SCALE_PX,
            "tracking_conf_thresh":PHOTO_TRACK_CONF_THRESH,
            "tolerance_px":COARSE_ALIGN_TOL_PX,"max_step_mm":COARSE_MAX_STEP_MM,
            "target_recovery":"same-height image homography + local patch + ROI detection; original logical ID",
            "calibration_status":"fixed J transferred to 534 mm photo pose using planar image homography; "
                                 "motion cross-check: 20261125_184039_091578_44296; hardware validation pending"},
        "fine_approach_z_mm":FINE_APPROACH_Z_MM,
        "fine_approach_z_speed":FINE_APPROACH_Z_SPEED,
        "fine_approach_z_acc":FINE_APPROACH_Z_ACC,
        "fine_approach_settle_s":0.0,
        "autofocus_mode":"continuous" if ibvs.AUTOFOCUS_CONTINUOUS else "node_then_lock",
        "retract_z_speed":RETRACT_Z_SPEED,"retract_z_acc":RETRACT_Z_ACC}


def run_cli(argv=None, *, entrypoint="robot_esd_pick_assembly_task", task_options=None,
            add_arguments=add_task_arguments, configure_run=configure_task):
    from servo_telemetry import run_visualized

    observation_config = None

    def configure(args):
        nonlocal observation_config
        configure_run(args)
        enabled = args.focus_learning or args.level_mode != "off" or args.xy_learning != "fixed"
        if args.observation_only and not (args.focus_learning or args.level_mode != "off"):
            raise SystemExit("--observation-only 需要启用对焦学习或倾角测量/调平")
        if enabled:
            from assembly_learning.config import ObservationConfig

            try:
                observation_config = ObservationConfig.load(
                    args.observation_config, detection_url=ibvs.YOLO_API_URL,
                    image_size=(ibvs.CAM_WIDTH, ibvs.CAM_HEIGHT), focus_enabled=args.focus_learning,
                    level_mode=args.level_mode, xy_mode=args.xy_learning, observation_only=args.observation_only,
                    focus_path=args.focus_config, xy_path=args.xy_config, level_path=args.level_config)
            except (OSError, TypeError, KeyError, ValueError) as error:
                raise SystemExit(f"观察学习配置错误：{error}") from error

    def control_config(mode):
        settings = task_control_config(mode)
        if observation_config is not None:
            cfg = observation_config
            settings["observation_learning"] = dict(
                fingerprint=cfg.fingerprint, camera_id=cfg.camera_id, focus=cfg.focus_enabled,
                level_mode=cfg.level_mode, xy_mode=cfg.xy_settings.mode, observation_only=cfg.observation_only)
        return settings

    def run(telemetry=None):
        if observation_config is None:
            return main(telemetry, task_options=task_options)
        return main(telemetry, task_options=task_options, observation_config=observation_config)

    assembly_offset = (task_options or {}).get("assembly_offset", ASSEMBLY_OFFSET_MM)
    return run_visualized(run, {
        "entrypoint": entrypoint, "controller": "fixed-J bounded variable-gain IBVS",
        "workpiece_type": "cover" if entrypoint == "robot_esd_pick_assembly_cover_task" else "rotary",
        "jacobian_px_per_mm": ibvs.J.tolist(), "gain": ASSEMBLY_SERVO_GAIN,
        "align_tol_px": ibvs.ALIGN_TOL_PX, "conf_thresh": ibvs.CONF_THRESH,
        "max_step_mm": ASSEMBLY_MAX_STEP_MM,
        "max_iterations": ASSEMBLY_MAX_SERVO_ITERATIONS,
        "max_detection_failures": ASSEMBLY_MAX_DETECTION_FAILURES,
        "historical_best_exit_enabled": False,
        "camera_size": [ibvs.CAM_WIDTH, ibvs.CAM_HEIGHT],
        "assembly_offset_mm": list(assembly_offset),
        "assembly_z_mm": ASSEMBLY_TARGET_Z_MM,
    }, argv=argv, configure_controller=control_config,
       add_arguments=add_arguments, configure_run=configure)


if __name__ == "__main__":
    raise SystemExit(run_cli())
