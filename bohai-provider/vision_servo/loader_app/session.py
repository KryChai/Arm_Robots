"""持久化上料臂分步测试；控制律保留原项目实现。"""
from __future__ import annotations
import hashlib, json, math, os, time, uuid
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
import cv2
import numpy as np
from loader_app.config.settings import AppSettings
from loader_app.core.exceptions import ConfigError, ServiceError
from loader_app.core.types import Pose, RobotRole
from loader_app.geometry import planar_orientation_compatible
from loader_app.pick_uv import validate_pick_uv
from parameters import common as COMMON
from loader_app.profile import (PickPlaceConfig, Waypoint, validate_path, validate_calibration,
    validate_policy, waypoint_pose, positive, vec)
from loader_app.reporting import draw_detection_boxes
from loader_app.runtime import ExecutionContext
from loader_app.scene import PickPlaceVision
from loader_app.servo import ServoHelpers
from loader_app.services.model_registry import get_model, ResultShape
from loader_app.types import PickedUVWorkpiece

STEPS = [
    ("move_pick", "01 到取料观察位", "ready", "pick_position"),
    ("detect_pick", "02 拍照识别工件圆环", "pick_position", "pick_observed"),
    ("align_pick", "03 视觉伺服圆心对中", "pick_observed", "pick_aligned"),
    ("descend_pick", "04 下降到磁吸接触高度", "pick_aligned", "pick_contact"),
    ("magnet_on", "05 开启磁吸并保存持件几何", "pick_contact", "holding_contact"),
    ("lift_pick", "06 磁吸后垂直抬升", "holding_contact", "holding_lifted"),
    ("transfer", "07 搬运到 AGV 底座上方", "holding_lifted", "above_base"),
    ("detect_base", "08 拍照识别底座圆环", "above_base", "base_observed"),
    ("align_place", "09 UV 视觉伺服对齐", "base_observed", "place_aligned"),
    ("descend_place", "10 下降到放置高度", "place_aligned", "place_contact"),
    ("magnet_off", "11 关闭磁吸释放工件", "place_contact", "released"),
    ("lift_place", "12 释放后垂直抬升", "released", "released_lifted"),
    ("retreat", "13 按示教路径退出", "released_lifted", "complete"),
]
DIAGNOSTICS = {"capture_pick":"取料拍照", "capture_base":"底座拍照",
               "detect_pick":"工件圆环识别", "detect_base":"底座圆环识别", "pose":"读取 TCP 位姿"}
ALL_ACTIONS = [s[0] for s in STEPS] + ["capture_pick","capture_base","pose"]
STEP_MAP = {s[0]:s for s in STEPS}
MODULES = {
    "pick": {"label":"识别并磁吸工件", "steps":[s[0] for s in STEPS[:6]], "end":"holding_lifted"},
    "place": {"label":"对齐底座并放置工件", "steps":[s[0] for s in STEPS[6:]], "end":"complete"},
}

def module_phases(module):
    return {STEP_MAP[step][2] for step in MODULES[module]["steps"]}

ROOT = Path(__file__).resolve().parents[1]

def write_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    temporary.replace(path)

def ring_data(ring):
    return {"center":ring.center.tolist(),"holes":ring.holes.tolist(),"radius":float(ring.radius),
            "coordinate_frame":"image_uv","coordinate_unit":"pixel"}

class LoaderSession(ServoHelpers):
    def __init__(self, profile_path, settings_path, session_path, *, mode="virtual",
                 piece_name="回转工件", log_callback=None, persist_session=True, auto_level=None):
        self.profile_path=Path(profile_path).resolve()
        self.settings_path=Path(settings_path).resolve()
        self.session_path=Path(session_path).resolve()
        self.persist_session = persist_session
        self.config=PickPlaceConfig.load(self.profile_path)
        self.piece=self.config.piece(piece_name)
        self.config.pieces=[self.piece]
        settings=AppSettings.load(self.settings_path, mode=mode)
        self.context=ExecutionContext(settings,log_callback)
        self.vision=PickPlaceVision(self.context,self.config,self.detect_image)
        legacy_xy = False
        if auto_level is None and self.persist_session and self.session_path.exists():
            try:
                stored = json.loads(self.session_path.read_text(encoding="utf-8"))
                if not isinstance(stored, dict):
                    raise ValueError("会话内容必须为对象")
                auto_level = stored.get("auto_level_config")
                legacy_xy = isinstance(auto_level,dict) and 'xy_learning' not in auto_level
            except (OSError, ValueError) as exc:
                raise ConfigError(f"会话文件无效: {exc}") from exc
        self.level_config = None
        self.level_runtime = None
        if auto_level is not None:
            from loader_app.auto_level.config import LevelConfig
            self.level_config = LevelConfig(auto_level, self.piece, self.context.is_virtual,legacy_xy=legacy_xy)
            if self.level_config.focus_learning is not None and not self.context.is_virtual:
                if settings.usb_camera.focus < 0:
                    raise ConfigError("对焦学习需要把 CAMERA_FOCUS 设为相机标定时使用的手动档位")
                self.vision.apply_focus = self._apply_workpoint_focus
        self.context.add_cancel_callback(self.cancel)
        identity={"profile":asdict(self.config),"settings":settings.to_dict(),"mode":mode,
            "geometry":"image-uv-pick-v1"}
        if self.level_config is not None:
            identity["auto_level"] = self.level_config.data
        piece_identity = identity["profile"]["pieces"][0]
        if not piece_identity["place_descent_waypoint_xyz"]:
            del piece_identity["place_descent_waypoint_xyz"]
        pick_uv = piece_identity["pick_uv"]
        if pick_uv["near_error_px"] is None and pick_uv["near_step_mm"] is None:
            # Older profiles used a single step limit and must retain their session fingerprint.
            del pick_uv["near_error_px"], pick_uv["near_step_mm"]
        self.fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        self.data=self.load()
        if self.level_config is not None:
            from loader_app.auto_level.runtime import LevelRuntime
            self.data["auto_level_config"] = self.level_config.data
            self.level_runtime = LevelRuntime(self)
            self.vision.rectify = self.level_runtime.rectify
        self.prepared=False
        self._preflight_done=False
        self._pick_reference_ready=False
        self.telemetry=None  # CLI owns this run; shared across pick/place contexts.
        self.run_directory: Path | None = None
        self.motion_observer = None
        self.return_cycles_enabled = False

    def _apply_workpoint_focus(self, camera, stage):
        focus = self.data.get("focus_workpoints", {}).get(f"{stage}_xy")
        if focus is not None:
            if type(focus) is not int or not 0 <= focus <= 1023:
                raise ConfigError("会话中的对焦档位无效")
            if camera.set_manual_focus(focus):
                self.context.wait(self.level_config.focus_learning.settle_s)

    def initial_data(self):
        initial = {"version":1,"session_id":uuid.uuid4().hex,"fingerprint":self.fingerprint,
            "mode":self.context.mode.value,"piece":self.piece.name,"phase":"ready",
            "holding":False,"blocked":False,"active_step":None,"pose":None,
            "outputs":{},"payload":-1,"events":[]}
        if self.level_config is not None:
            initial["auto_level_config"] = self.level_config.data
        return initial

    def load(self):
        if not self.persist_session or not self.session_path.exists():
            return self.initial_data()
        try:
            d=json.loads(self.session_path.read_text(encoding="utf-8"))
            if d["version"]!=1 or d["fingerprint"]!=self.fingerprint:
                raise ConfigError("会话与当前模式/工件/标定/设备配置不一致，请选择对应会话或新文件")
            if d["phase"] not in {"ready",*(s[3] for s in STEPS)}:
                raise ConfigError("会话阶段无效")
            if d["pose"] is not None: vec(d["pose"],6,"会话位姿")
            if d.get("active_step"): d["blocked"]=True
            if "picked" in d:
                if d["picked"].get("coordinate_frame") != "image_uv":
                    raise ConfigError("持件数据必须为新的像素坐标记录，请创建新会话")
                vec(d["picked"]["center_uv"],2,"持件 UV 圆心")
                holes=np.asarray(d["picked"]["holes_uv"],dtype=float)
                if (holes.ndim != 2 or holes.shape[1] != 2
                        or not self.piece.min_required_holes <= len(holes) <= self.piece.expected_holes
                        or not np.isfinite(holes).all()):
                    raise ConfigError("持件孔位数据无效")
                positive(d["picked"]["radius_px"],"持件像素圆环半径")
            return d
        except (OSError,ValueError,KeyError,TypeError) as exc:
            raise ConfigError(f"会话文件无效: {exc}") from exc

    @property
    def report_dir(self):
        if not self.persist_session:
            return self.session_path.parent
        return self.session_path.parent/"runs"/self.data["session_id"]

    @property
    def capture_dir(self):
        return (self.run_directory or self.report_dir) / "captures"

    @property
    def next_step(self):
        return next((s[0] for s in STEPS if s[2]==self.data["phase"]),None)

    def cancel(self):
        r=self.context._robots.get(RobotRole.LOADER)
        if r is not None and r.is_connected: r.stop()

    def close(self):
        writer = getattr(self, "_async_writer", None)
        if writer is not None:
            writer.close()
            self._async_writer = None
        process = getattr(self, "_live_proc", None)
        if process is not None:
            try:
                process.terminate()
            except Exception:
                pass
            self._live_proc = None
        self.context.close()

    @contextmanager
    def exclusive(self):
        self.session_path.parent.mkdir(parents=True,exist_ok=True)
        lock=self.session_path.with_name(self.session_path.name+".lock")
        try: fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError as exc:
            raise ServiceError(f"会话正在使用或上次异常退出留下锁文件: {lock}") from exc
        try:
            with os.fdopen(fd,"w") as stream: stream.write(str(os.getpid()))
            self.data=self.load()
            yield
        finally: lock.unlink(missing_ok=True)

    def save(self, *, update_pose=True):
        r=self.context._robots.get(RobotRole.LOADER)
        pose_error=None
        if r is not None and r.is_connected and update_pose:
            try:
                self.data["pose"]=r.get_tcp_pose().as_list()
                self.data["pose_unverified"]=False
            except Exception as exc:
                self.data["pose_unverified"]=True
                self.data["blocked"]=True
                self.data["pose_read_error"]=str(exc)
                pose_error=exc
            if self.context.is_virtual:
                self.data["outputs"]={str(k):v for k,v in r.outputs.items()}
                self.data["payload"]=r.payload
        if self.persist_session:
            write_json(self.session_path,self.data)
        write_json(self.report_dir/"report.json",self.data)
        configuration_path=self.report_dir/"configuration.json"
        if not configuration_path.exists():
            devices=self.context.settings.to_dict()
            devices["robot"].pop("password",None)
            write_json(configuration_path,{"profile":asdict(self.config),"devices":devices,
                "profile_path":str(self.profile_path),"fingerprint":self.fingerprint,
                "geometry":"image-uv-pick-v1"})
        if pose_error is not None:
            raise ServiceError(f"检查点位姿读取失败，状态已保存并阻止继续: {pose_error}") from pose_error

    def record(self, phase, *, update_pose=None, persist=True, **values):
        entry={"time":time.time(),"event":phase,"stage":self.data["phase"],**values}
        if persist:
            self.data["events"].append(entry)
        try:
            if persist:
                self.save(update_pose=not getattr(self,"_diagnostic",False) if update_pose is None else update_pose)
        finally:
            if self.telemetry is not None:
                details={key:value for key,value in entry.items() if key!="event"}
                details.setdefault("phase",self.data["phase"])
                details.setdefault("step",self.data.get("active_step") or "")
                if not any(key in details for key in ("pose","pose_axis_angle","actual_pose")):
                    details["pose"]=self.data.get("pose")
                self.telemetry.record(phase,**details)

    def validate_step(self, step):
        from parameters.build import validate_common
        validate_common()
        if step not in ALL_ACTIONS: raise ConfigError(f"未知步骤: {step}")
        p=self.piece; real=not self.context.is_virtual
        if self.level_config is not None:
            if step == "transfer" and any(w.joints for w in p.transfer_path):
                raise ConfigError("自动调平后搬运需使用 TCP 示教路径，不能覆盖为旧关节姿态")
            if step == "transfer" and real and (
                    not self.level_config.data['base_ellipse_endpoint'] or not self.level_config.data['base_ring_radius_mm']):
                raise ConfigError("自动调平全流程需配置底座椭圆接口和实测孔圈半径，以独立验证放置平面")
        if step=="pose":
            if real and not self.context.settings.robot.use_active_tcp:
                raise ConfigError("必须读取实际工具 TCP")
            return
        pick=step in {"move_pick","detect_pick","align_pick","descend_pick","magnet_on","lift_pick","capture_pick"}
        cal=p.pick_calibration if pick else p.place_calibration
        if real:
            self.context.settings.usb_camera.validate(cal.image_size, require_4k=True)
            if step.startswith("capture"):
                return
        if real and self.config.simulation:
            raise ConfigError("禁止真机使用仿真配置")
        if self.context.is_virtual and not self.config.simulation:
            raise ConfigError("离线分步测试需使用 simulation=true 的投影场景")
        if real and not self.context.settings.robot.use_active_tcp:
            raise ConfigError("上料臂必须使用实际工具 TCP")
        if min(cal.image_width,cal.image_height)<1:
            raise ConfigError("图像分辨率必须有效")
        if not real:
            validate_calibration(cal,False)  # Simulator geometry only; never used by the real pickup controller.
        if pick:
            validate_pick_uv(p.pick_uv)
        if step in {"detect_pick","detect_base","align_pick","align_place","move_pick"} or step.startswith("capture"):
            if p.expected_holes<3: raise ConfigError("请填写实际圆环孔数（至少 3），不能从模型名推断")
            if not real:
                for attr in ("radius_mm","ring_tolerance_mm"):
                    positive(getattr(p,attr),attr)
            validate_policy(p.pickup if pick else p.alignment)
            try: model=get_model(p.pick_model if pick else p.base_model)
            except KeyError as exc: raise ConfigError("圆环识别模型未配置") from exc
            if model.shape is not ResultShape.CIRCLE_FIT:
                raise ConfigError("需要返回全部圆环孔位的接口")
        if self.context.is_virtual: validate_path(p.pick_path if pick else p.transfer_path)
        paths={"move_pick":p.pick_path,"transfer":p.transfer_path,"retreat":p.loader_retreat_path}
        if step in paths: validate_path(paths[step], allow_xyz_only=real and step=="move_pick")
        if pick:
            contact_z = p.pick_contact_z_mm
            if contact_z is None:
                if step in {"descend_pick", "magnet_on"}:
                    raise ConfigError("请先填写实测的取件接触高度 PICK_CONTACT_Z_MM")
            else:
                if not math.isfinite(contact_z): raise ConfigError("取件接触高度无效")
                if p.pick_path and waypoint_pose(p.pick_path[-1])[2]<=contact_z:
                    raise ConfigError("取料观察高度必须高于接触高度")
        elif step not in {"retreat","capture_base","detect_base"}:
            if not math.isfinite(p.place_contact_z_mm): raise ConfigError("放置接触高度无效")
            if p.transfer_path and waypoint_pose(p.transfer_path[-1])[2]<=p.place_contact_z_mm:
                raise ConfigError("底座观察高度必须高于放置高度")
            if step == "descend_place" and p.place_descent_waypoint_xyz:
                _, _, waypoint_z = vec(p.place_descent_waypoint_xyz, 3, "放置下降途经点 XYZ")
                if waypoint_z <= p.place_contact_z_mm or (
                    p.transfer_path and waypoint_z >= waypoint_pose(p.transfer_path[-1])[2]
                ):
                    raise ConfigError("放置下降途经点 Z 必须位于底座观察高度与接触高度之间")
            if p.pick_path and p.transfer_path:
                a,b=waypoint_pose(p.pick_path[-1]),waypoint_pose(p.transfer_path[-1])
                if len(a) == 3:
                    a = self.data.get("pick_aligned_pose")
                    if self.level_config is not None:
                        a = self.data.get("auto_level_result", {}).get("observation_pose")
                if a is not None and not planar_orientation_compatible(Pose.from_sequence(a),Pose.from_sequence(b)):
                    raise ConfigError("平面对齐要求取放姿态仅相差绕基坐标 Z 轴的旋转")
            if real and p.pick_calibration.image_size != cal.image_size:
                raise ConfigError("同一 USB 相机的取放图像分辨率应一致")
        if p.magnetic_do<0 or p.payload_loaded< -1 or p.payload_empty< -1:
            raise ConfigError("磁吸 IO 或负载编号无效")

    def robot(self, stage="pick", *, movement=False):
        settings=self.context.settings
        created=not self.context._robots
        if self.context.is_virtual and created:
            settings.virtual_robot=replace(settings.virtual_robot,
                initial_pose=self.data["pose"] or settings.virtual_robot.initial_pose,motion_delay_s=0)
        r=self.context.get_robot()
        r.motion_observer = self.motion_observer
        if self.context.is_virtual and created:
            r.outputs={int(k):v for k,v in self.data["outputs"].items()}
            r.payload=self.data["payload"]
        if not self.context.is_virtual:
            cal=self.piece.pick_calibration if stage=="pick" else self.piece.place_calibration
            actual=vec(r.get_tcp_offset(),6,"实际工具 TCP")
            baseline=self.data.get("tool_tcp_offset")
            if baseline is not None and not np.allclose(actual,baseline,atol=1e-6,rtol=0):
                raise ConfigError("实际工具 TCP 与本轮会话开始时不一致")
            if stage!="pick" and cal.expected_tcp_offset and not np.allclose(actual,cal.expected_tcp_offset,atol=1e-6,rtol=0):
                raise ConfigError("当前实际 TCP 与放料配置不一致")
            self.data["tool_tcp_offset"]=actual.tolist()
        if movement:
            if self.data["pose"] is not None:
                self.check_pose(r.get_tcp_pose(),Pose.from_sequence(self.data["pose"]))
            if not self.prepared: r.prepare(); self.prepared=True
        return r

    def save_keyframe(self, frame, reason):
        path = self.save_image(frame, reason, force=True)
        self.record("keyframe_saved", persist=False, update_pose=False, reason=reason,
                    image=path, frame_timestamp=frame.timestamp)
        return path

    def save_image(self, frame, tag, *, force=False):
        from parameters.common import SAVE_KEYFRAMES_ONLY
        self._last_capture_frame = frame
        seen = getattr(self, "_capture_keys", set())
        key = (self.data.get("active_step"), tag)
        important = force or tag.startswith(("capture_", "preflight")) or "final" in tag
        if SAVE_KEYFRAMES_ONLY and key in seen and not important:
            frame.path = None
            return None
        seen.add(key)
        self._capture_keys = seen
        if force and frame.path and Path(frame.path).is_file():
            return frame.path
        capture_dir = self.capture_dir
        capture_dir.mkdir(parents=True, exist_ok=True)
        path = capture_dir / f"{tag}-{time.time_ns()}.png"
        ok,buffer=cv2.imencode(".png",frame.image)
        if not ok: raise ServiceError("图像编码失败")
        path.write_bytes(buffer.tobytes())
        frame.path = str(path)
        self.record("frame_captured", persist=False, update_pose=False, capture_tag=tag,
                    image=frame.path, frame_timestamp=frame.timestamp, size=[frame.width, frame.height])
        for model, result in getattr(frame, "_detection_results", {}).items():
            self._save_detection_boxes(frame, model, result)
        return frame.path

    def detect_image(self, model, frame, confidence, *, image=None):
        source = frame.image if image is None else image
        result = self.context.get_detection_client().detect_image(model, source, confidence)
        if not hasattr(frame, "_detection_results"):
            frame._detection_results = {}
        frame._detection_results[model] = result
        self._save_detection_boxes(frame, model, result)
        return result

    def _save_detection_boxes(self, frame, model, result):
        if not frame.path:
            return
        annotated, count = draw_detection_boxes(frame.image, result.detections)
        if annotated is not None and frame.path:
            raw_path = Path(frame.path)
            output_path = raw_path.with_name(f"{raw_path.stem}-{model}-boxes.png")
            self._image_writer().submit(output_path, annotated)
            self.record("detection_boxes_saved", persist=False, update_pose=False, model=model,
                        image=frame.path, annotated_image=str(output_path), box_count=count,
                        frame_timestamp=frame.timestamp)

    def observe_ring(self, piece, stage, robot, *, capture_tag=None):
        frame,result,pose,ring=super().observe_ring(piece,stage,robot,capture_tag=capture_tag)
        self.record("ring_observed",persist=False,update_pose=False,observation_stage=stage,
            center_uv=ring.center.tolist(),holes_uv=ring.holes.tolist(),radius_px=ring.radius,
            fit_residual_px=ring.residual,hole_count=len(ring.holes),pose=pose.as_list(),
            confidence=min((d.confidence for d in result.detections),default=None),
            image=frame.path,frame_timestamp=frame.timestamp,model=getattr(result,"task",piece.pick_model),
            backend_response=getattr(result,"raw",{}),**getattr(self,"_last_observation_metrics",{}))
        self.data[f"last_{stage}_ring"]=ring_data(ring)
        self.data[f"last_{stage}_observation_pose"]=pose.as_list()
        self.preview(stage,frame,np.vstack([ring.center,ring.holes]),
            f"{piece.name} {stage} 圆环识别")
        return frame,result,pose,ring

    def capture(self, stage):
        if self.context.is_virtual:
            pose=Pose.from_sequence(self.data["pose"] or self.context.settings.virtual_robot.initial_pose)
            class StaticPose:
                def get_tcp_pose(self): return pose
            frame,_,_=self.vision.observe(self.piece,stage,StaticPose())
        else:
            calibration = self.piece.pick_calibration if stage == "pick" else self.piece.place_calibration
            frame = self.vision.capture_usb(calibration, stage=stage)
        path=self.save_image(frame,f"capture_{stage}")
        self.preview("capture",frame,[],f"拍照 {frame.width}×{frame.height}")
        self.record("captured",stage=stage,image=path,size=[frame.width,frame.height])
        return path

    def preflight(self):
        if not self.context.is_virtual and not self._preflight_done:
            frame = self.vision.capture_usb(self.piece.pick_calibration)
            self.save_image(frame, "preflight")
            if not self.context.get_detection_client().health(): raise ServiceError("识别服务未就绪")
            self._preflight_done=True

    def move_z(self, robot, z, *, use_joint_motion=False, segment=False):
        pose=robot.get_tcp_pose()
        if self.level_config is not None and self.data.get("active_step") in {"descend_pick", "lift_pick", "descend_place", "lift_place"}:
            self.level_runtime.move_along_normal(robot, z)
            return
        move = robot.move_tcp_joint if use_joint_motion else robot.move
        motion_kind = "vertical_joint_waypoints" if use_joint_motion else "vertical_line"
        travel = z - pose.z
        if abs(travel) <= COMMON.POSE_XYZ_TOL_MM:
            return
        if self.context.is_virtual:
            steps = [(z, False)]
        elif travel > 0:
            # 抬升一步到位。
            steps = [(z, True)]
        else:
            if use_joint_motion:
                fast_end = z + min(abs(travel), COMMON.Z_APPROACH_MM)
                steps = []
                if segment:
                    # 关节分段下降：每段 40mm，避免 DJ 插补在长距离上偏离过大。
                    height = pose.z
                    while height - fast_end > COMMON.Z_LINE_SEGMENT_MM:
                        height -= COMMON.Z_LINE_SEGMENT_MM
                        steps.append((height, True))
                    steps.append((fast_end, True))
                elif abs(fast_end - pose.z) > COMMON.POSE_XYZ_TOL_MM:
                    steps.append((fast_end, True))
                steps.append((z, False))
            else:
                # 笛卡尔直线分段下降，避免单段过长的直线运动被控制器拒绝。
                steps = []
                height = pose.z
                while height - z > COMMON.Z_LINE_SEGMENT_MM:
                    height -= COMMON.Z_LINE_SEGMENT_MM
                    steps.append((height, False))
                steps.append((z, False))
        for height, fast in steps:
            target=Pose(pose.x,pose.y,height,pose.rx,pose.ry,pose.rz)
            self.context.raise_if_cancelled()
            started=time.monotonic()
            self.record("motion_started",persist=False,target_pose=target.as_list(),motion_kind=motion_kind,update_pose=False)
            move(target,speed=COMMON.Z_FAST_SPEED if fast else COMMON.Z_SPEED,
                 acc=COMMON.Z_FAST_ACC if fast else COMMON.Z_ACC,block=True)
            actual=robot.get_tcp_pose()
            self.check_pose(actual,target)
            self.record("motion_completed",persist=False,target_pose=target.as_list(),actual_pose=actual.as_list(),
                duration_s=time.monotonic()-started,motion_kind=motion_kind,update_pose=False)

    def _place_contact_pose(self, aligned_pose):
        z = self.piece.place_contact_z_mm
        if self.level_config is not None:
            from loader_app.auto_level.runtime import approach_pose
            return approach_pose(aligned_pose.as_list(), z, self.level_config.camera_rotation)
        return replace(aligned_pose, z=z)

    def _descend_place(self, robot):
        self.verify_place(robot)
        waypoint_xyz = self.piece.place_descent_waypoint_xyz
        if waypoint_xyz is None:
            self.move_z(robot, self.piece.place_contact_z_mm, use_joint_motion=True, segment=True)
            return

        aligned = Pose.from_sequence(self.data["place_aligned_pose"])
        current = robot.get_tcp_pose()
        self.check_pose(current, aligned)
        if not waypoint_xyz:
            self.record("place_descent_waypoint_reached", target_pose=aligned.as_list(),
                        actual_pose=current.as_list(), placeholder=True)
            self.move_z(robot, self.piece.place_contact_z_mm, use_joint_motion=True, segment=True)
            return

        waypoint = Pose(*waypoint_xyz, aligned.rx, aligned.ry, aligned.rz)
        contact = self._place_contact_pose(aligned)
        if not contact.z < waypoint.z < min(current.z, aligned.z):
            raise ServiceError("放置下降途经点 Z 必须低于实际对齐位且高于接触位")
        start_xyz = np.asarray(current.as_list()[:3])
        for target in (waypoint, contact):
            end_xyz = np.asarray(target.as_list()[:3])
            segments = max(1, math.ceil(np.linalg.norm(end_xyz-start_xyz) / COMMON.Z_LINE_SEGMENT_MM))
            for xyz in np.linspace(start_xyz, end_xyz, segments+1)[1:]:
                point = [*xyz.tolist(), aligned.rx, aligned.ry, aligned.rz]
                if self.level_runtime is not None:
                    self.level_runtime.move(point, speed=COMMON.Z_SPEED, acc=COMMON.Z_ACC)
                else:
                    self.path(robot, [Waypoint(pose=point, speed=COMMON.Z_SPEED, acc=COMMON.Z_ACC)])
            if target is waypoint:
                self.record("place_descent_waypoint_reached", target_pose=waypoint.as_list(),
                            actual_pose=robot.get_tcp_pose().as_list(), placeholder=False)
            start_xyz = end_xyz

    def picked(self):
        d=self.data.get("picked")
        if not d or self.data["holding"] is not True:
            raise ServiceError("缺少有效持件几何或磁吸状态不明确")
        if d.get("coordinate_frame")!="image_uv":
            raise ServiceError("持件记录不是像素参考，不能继续 UV 流程")
        return PickedUVWorkpiece(self.data["session_id"],self.piece.name,
            np.array(d["center_uv"]),np.array(d["holes_uv"]),d["radius_px"])

    def run_step(self, step):
        with self.exclusive(): return self._run_step(step)

    def _run_step(self, step):
        self.context.raise_if_cancelled(); self.validate_step(step)
        diagnostic=step in DIAGNOSTICS; self._diagnostic=diagnostic
        if self.data.get("return_cycles") and not self.return_cycles_enabled and not diagnostic:
            raise ServiceError("往返试验会话不能继续普通放置流程，请使用新会话")
        if self.data["blocked"] and not diagnostic:
            raise ServiceError("上次动作中断，状态待核查；请先检查现场/位姿，再使用 --recover 确认恢复")
        if not diagnostic:
            expected=STEP_MAP[step][2]
            repeat=(step=="align_pick" and self.data["phase"]=="pick_aligned") or (
                step=="align_place" and self.data["phase"]=="place_aligned")
            if self.data["phase"]!=expected and not repeat:
                raise ServiceError(f"{step} 要求 {expected}，当前 {self.data['phase']}；下一步 {self.next_step}")
        if step.startswith("capture"): return self.capture("pick" if step=="capture_pick" else "place")
        if step=="pose":
            actual=self.robot("pick" if self.data["phase"] in {"ready","pick_position","pick_observed","pick_aligned","pick_contact"} else "place").get_tcp_pose().as_list() if self.context.is_virtual else self.context.get_robot().get_tcp_pose().as_list()
            self.record("pose_read",actual_pose=actual)
            return actual
        stage="pick" if step in {"move_pick","detect_pick","align_pick","descend_pick","magnet_on","lift_pick"} else "place"
        if step=="move_pick": self.preflight()
        if step == "detect_pick" and self.level_config is not None and self.data["phase"] == "pick_position":
            from loader_app.auto_level.runtime import ensure_levelled
            ensure_levelled(self)
        if step == "detect_base" and self.level_config is not None and self.data["phase"] == "above_base":
            self.level_runtime.verify_destination()
        if diagnostic:
            r=self.robot(stage)
            _,_,pose,ring=self.observe_ring(self.piece,stage,r)
            self.record("ring_detected",stage=stage,ring=ring_data(ring))
            if not self.data["blocked"] and self.data["phase"]==STEP_MAP[step][2]:
                if self.data["pose"] is not None:
                    self.check_pose(pose,Pose.from_sequence(self.data["pose"]))
                self.data["phase"]=STEP_MAP[step][3]
                self.record("step_completed",step=step,holding=self.data["holding"])
                self.context.log(f"{STEP_MAP[step][1]} 完成；阶段 {self.data['phase']}")
            return ring_data(ring)
        # Verify the prior checkpoint BEFORE any new checkpoint write or enabling.
        r=self.robot(stage)
        if self.data["pose"] is not None: self.check_pose(r.get_tcp_pose(),Pose.from_sequence(self.data["pose"]))
        self.data["active_step"]=step; self.data["error"]=""; self.save()
        started=time.monotonic()
        self.record("step_started",step=step,update_pose=False)
        self.context.log(f"[步骤] {STEP_MAP[step][1]} 开始；持件={self.data['holding']}")
        try:
            r=self.robot(stage,movement=True); p=self.piece
            if step=="move_pick":
                self.path(r,p.pick_path); self.data["pick_clearance_z"]=r.get_tcp_pose().z
            elif step=="align_pick":
                self._pick_reference_ready=False
                ring=self.center_pick(r)
                self.data["pick_ring"]=ring_data(ring)
                self.data["pick_aligned_pose"]=r.get_tcp_pose().as_list()
            elif step=="descend_pick":
                if not self._pick_reference_ready:
                    from loader_app.pick_workflow import save_uv_reference
                    save_uv_reference(self, locked=True)
                self.check_pose(r.get_tcp_pose(),Pose.from_sequence(self.data["pick_uv_reference"]["robot_pose_at_capture"]))
                self.move_z(r,p.pick_contact_z_mm,use_joint_motion=True)
                self._pick_reference_ready=False
            elif step=="magnet_on":
                expected=Pose.from_sequence(self.data["pick_aligned_pose"]); expected.z=p.pick_contact_z_mm
                if self.level_config is not None:
                    from loader_app.auto_level.runtime import approach_pose
                    expected = approach_pose(self.data["pick_aligned_pose"], p.pick_contact_z_mm,
                                             self.level_config.camera_rotation)
                grasp_pose = r.get_tcp_pose()
                self.check_pose(grasp_pose,expected)
                reference=self.data["pick_uv_reference"]
                self.data["picked"]={"coordinate_frame":"image_uv", "coordinate_unit":"pixel",
                    "center_uv":reference["ring_center_uv"], "holes_uv":reference["holes_uv"],
                    "radius_px":reference["radius_px"], "reference_json":reference["reference_json"],
                    "robot_pose_at_capture":reference["robot_pose_at_capture"]}
                self.data["holding"]="uncertain"; self.save()
                self.context.raise_if_cancelled(); r.set_digital_output(p.magnetic_do,p.magnetic_on)
                self.data["holding"]=True; self.save()
                self.record("magnet_output",channel=p.magnetic_do,value=p.magnetic_on,holding=True,
                            pose=grasp_pose.as_list())
                if p.payload_loaded>=0: r.set_payload(p.payload_loaded)
            elif step=="lift_pick":
                self.picked(); self.move_z(r,self.data["pick_clearance_z"],use_joint_motion=True)
            elif step=="transfer":
                self.picked(); self.path(r,p.transfer_path)
                self.data["place_clearance_z"]=r.get_tcp_pose().z
            elif step=="align_place":
                targets,error,points=self.center_place(r,self.picked())
                self.data["alignment"]={"targets":targets.tolist(),"error":error.tolist(),"points":points.tolist()}
                self.data["place_aligned_pose"]=r.get_tcp_pose().as_list()
            elif step=="descend_place":
                self._descend_place(r)
            elif step=="magnet_off":
                self.picked()
                expected = self._place_contact_pose(Pose.from_sequence(self.data["place_aligned_pose"]))
                self.check_pose(r.get_tcp_pose(),expected)
                self.data["holding"]="uncertain"; self.save()
                self.context.raise_if_cancelled(); r.set_digital_output(p.magnetic_do,not p.magnetic_on)
                self.data["holding"]=False; self.save()
                self.record("magnet_output",channel=p.magnetic_do,value=not p.magnetic_on,holding=False)
                if p.payload_empty>=0: r.set_payload(p.payload_empty)
            elif step=="lift_place":
                if self.data["holding"] is not False: raise ServiceError("释放状态不明确，禁止继续")
                self.move_z(r,self.data["place_clearance_z"],use_joint_motion=True)
            elif step=="retreat": self.path(r,p.loader_retreat_path)
            self.data["phase"]=STEP_MAP[step][3]; self.data["active_step"]=None
            duration=time.monotonic()-started
            self.record("step_completed",step=step,holding=self.data["holding"],duration_s=duration)
            self.context.log(f"{STEP_MAP[step][1]} 完成；阶段 {self.data['phase']}；耗时 {duration:.3f}s")
            return self.data["phase"]
        except BaseException as exc:
            self.data["blocked"]=True; self.data["error"]=str(exc)
            try: self.cancel()
            except Exception as stop_error: self.context.log(f"停止失败: {stop_error}",level="ERROR")
            last_frame = getattr(self, "_last_capture_frame", None)
            if last_frame is not None:
                try: self.save_keyframe(last_frame, f"{step}_failed")
                except Exception as image_error:
                    self.context.log(f"失败关键帧保存失败: {image_error}", level="WARNING")
            try: self.record("step_failed",step=step,error=str(exc),holding=self.data["holding"],duration_s=time.monotonic()-started)
            except Exception as save_error: self.context.log(f"异常记录保存失败: {save_error}",level="ERROR")
            raise

    def verify_place(self, robot):
        raise ServiceError("下降前复核必须由四点或六点 UV 控制器执行")

    def run_module(self, module):
        """持有同一个锁，执行当前模块余下步骤，精确停在模块边界。"""
        if module not in MODULES:
            raise ConfigError(f"未知模块: {module}")
        with self.exclusive():
            self.context.raise_if_cancelled()
            if self.data["blocked"]:
                raise ServiceError("上次动作中断，需核查并恢复会话后再启动模块")
            group=MODULES[module]
            phase=self.data["phase"]
            if phase==group["end"]:
                return phase  # Repeated launch never repeats pickup or release.
            if phase not in module_phases(module):
                if module=="place":
                    raise ServiceError("放置模块需要先完成识别磁吸模块，并使用同一会话文件")
                raise ServiceError("当前会话已进入放置模块；取件模块不能覆盖已有持件或放置状态")
            if module=="place" and phase not in {"released","released_lifted"}:
                self.picked()  # Reject missing / uncertain geometry before opening any device.
            codes=group["steps"]
            start=next(i for i,code in enumerate(codes) if STEP_MAP[code][2]==phase)
            for code in codes[start:]:
                self.validate_step(code)
            self.record("module_started",module=module,label=group["label"],update_pose=False)
            for code in codes[start:]:
                self._run_step(code)
            if self.data["phase"]!=group["end"]:
                raise ServiceError("模块未到达预定结束阶段")
            self.record("module_completed",module=module,label=group["label"])
            return self.data["phase"]

    def run_all(self):
        with self.exclusive():
            start=next((i for i,s in enumerate(STEPS) if s[2]==self.data["phase"]),len(STEPS))
            for step in STEPS[start:]: self.validate_step(step[0])
            while self.next_step: self._run_step(self.next_step)
            return self.data["phase"]

    def recover(self):
        """操作员核查后的明确恢复；不伪造成功。"""
        with self.exclusive():
            if self.data.get("return_cycles"):
                raise ServiceError("往返试验中断后请核查现场和持件状态，再用新会话开始")
            if self.data["holding"]=="uncertain":
                raise ServiceError("磁吸命令结果不明确，需人工核实 IO/工件，不支持自动恢复")
            stage="pick" if self.data["phase"] in {"ready","pick_position","pick_observed","pick_aligned","pick_contact"} else "place"
            r=self.robot(stage)
            if self.data["pose"] is not None: self.check_pose(r.get_tcp_pose(),Pose.from_sequence(self.data["pose"]))
            step=self.data.get("active_step")
            if step=="magnet_on" and self.data["holding"] is True:
                if self.piece.payload_loaded>=0: r.set_payload(self.piece.payload_loaded)
                self.data["phase"]="holding_contact"
            elif step=="magnet_off" and self.data["holding"] is False:
                if self.piece.payload_empty>=0: r.set_payload(self.piece.payload_empty)
                self.data["phase"]="released"
            self.data["active_step"]=None; self.data["blocked"]=False
            self.record("operator_recovered")
