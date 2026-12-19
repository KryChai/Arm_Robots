import json
from pathlib import Path
import numpy as np
import pytest
from loader_app.session import LoaderSession, ROOT, STEPS, write_json
from parameters.build import default_paths
SIM_PROFILE, DEVICE_SETTINGS = default_paths("virtual", 6)
FIELD_PROFILE, _ = default_paths("real", 6)
from loader_app.core.exceptions import CameraError, ConfigError, ServiceError
from loader_app.core.types import Pose, RobotRole
from loader_app.runtime import ExecutionCancelled

@pytest.fixture
def make(tmp_path):
    sessions=[]
    def factory(piece="回转工件",profile=None,mode="virtual",session=None):
        s=LoaderSession(profile or SIM_PROFILE,DEVICE_SETTINGS,
            session or tmp_path/f"{piece}.json",piece_name=piece,mode=mode)
        sessions.append(s); return s
    yield factory
    for s in sessions: s.close()

def through(s,last):
    for step,_,_,_ in STEPS:
        s.run_step(step)
        if step==last: return




@pytest.mark.parametrize("step",["magnet_on","magnet_off","transfer","descend_place","retreat"])
def test_out_of_order_never_connects_or_moves(make,step,monkeypatch):
    s=make()
    monkeypatch.setattr(s.context,"get_robot",lambda **kw:pytest.fail("应在连接前拒绝"))
    with pytest.raises(ServiceError,match="要求"): s.run_step(step)


def test_cancel_held_does_not_release(make):
    s=make(); through(s,"lift_pick"); r=s.robot()
    s.context.request_cancel()
    with pytest.raises(ExecutionCancelled): s.run_step("transfer")
    s.close(); assert r.outputs[s.piece.magnetic_do] is True
    assert s.data["holding"] is True

def test_uncertain_magnet_io_survives_restart(make,monkeypatch):
    s=make(); through(s,"descend_pick")
    def fails(index,value): raise ServiceError("IO 中途失败")
    monkeypatch.setattr(s.robot(),"set_digital_output",fails)
    with pytest.raises(ServiceError,match="中途"): s.run_step("magnet_on")
    assert s.data["holding"]=="uncertain"
    restarted=make()
    assert restarted.data["holding"]=="uncertain" and restarted.data["blocked"]
    with pytest.raises(ServiceError,match="不支持自动恢复"): restarted.recover()

def test_pose_drift_not_replaced_by_diagnostic(make):
    s=make(); s.run_step("move_pick")
    expected=list(s.data["pose"]); r=s.robot()
    r.move(r.get_tcp_pose().offset_by(Pose(x=5)),speed=10,acc=10,block=True)
    s.run_step("pose")
    assert s.data["pose"]==expected
    with pytest.raises(ServiceError,match="位姿"): s.run_step("detect_pick")
    assert s.data["phase"]=="pick_position" and s.data["pose"]==expected
    with pytest.raises(ServiceError,match="要求"): s.run_step("move_pick")
    assert s.data["pose"]==expected

def test_profile_or_mode_change_rejected(make,tmp_path):
    s=make(); s.run_step("move_pick"); s.close()
    data=json.loads((SIM_PROFILE).read_text(encoding="utf-8"))
    data["pieces"][0]["radius_mm"]+=1
    p=tmp_path/"changed.json"; write_json(p,data)
    with pytest.raises(ConfigError,match="不一致"): make(profile=p)
    with pytest.raises(ConfigError,match="不一致"): make(mode="real")

def test_active_checkpoint_after_crash_blocks_motion(make):
    s=make(); s.run_step("move_pick"); s.data["active_step"]="align_pick"; s.save(); s.close()
    restarted=make()
    assert restarted.data["blocked"]
    with pytest.raises(ServiceError,match="中断"): restarted.run_step("align_pick")

def test_session_lock_rejects_second_writer(make):
    s=make()
    with s.exclusive():
        with pytest.raises(ServiceError,match="正在使用"): make().run_step("move_pick")

def test_capture_only_does_not_connect_robot(make,monkeypatch):
    s=make()
    monkeypatch.setattr(s.context,"get_robot",lambda **kw:pytest.fail("拍照不应连接机器人"))
    image=s.run_step("capture_pick")
    assert Path(image).is_file()
    assert s.data["phase"]=="ready" and s.data["pose"] is None

def test_real_camera_only_allows_empty_handeye(make, monkeypatch, usb_video_input):
    s = make(mode="real", profile=FIELD_PROFILE)
    open_stream, stream = usb_video_input
    assert s.piece.pick_calibration.image_size == s.piece.place_calibration.image_size == (3840, 2160)
    stream.read.return_value = (True, np.zeros((2160, 3840, 3), dtype=np.uint8))
    monkeypatch.setattr(s.context, "get_robot", lambda **kw: pytest.fail("相机测试不应连接机器人"))
    monkeypatch.setattr(s.context, "get_detection_client", lambda: pytest.fail("相机测试不应调用检测服务"))
    for step in ("capture_pick", "capture_base"):
        assert Path(s.run_step(step)).is_file()
    assert open_stream.call_count == 1
    assert s.data["phase"] == "ready"
    s.close()
    stream.release.assert_called_once_with()

def test_real_simulation_rejected_before_devices(make,monkeypatch):
    s=make(mode="real")
    monkeypatch.setattr(s.context,"get_robot",lambda **kw:pytest.fail("不得连接"))
    monkeypatch.setattr(s.context,"get_camera",lambda *a,**kw:pytest.fail("不得连接"))
    with pytest.raises(ConfigError,match="真机"): s.run_step("move_pick")

def test_read_only_detection_does_not_prepare_or_magnet(make,monkeypatch):
    s=make(); r=s.robot()
    monkeypatch.setattr(r,"prepare",lambda:pytest.fail("识别不应使能"))
    s.run_step("detect_pick")
    assert s.data["phase"]=="ready" and not r.outputs




def test_travel_limit_before_magnet(make):
    s=make(); through(s,"detect_pick"); s.piece.pickup.max_travel_mm=.1
    with pytest.raises(ServiceError,match="累计平移"): s.run_step("align_pick")
    assert not s.robot().outputs and not s.data["holding"]

def test_repeat_alignment_without_other_moves(make):
    s=make(); through(s,"align_pick")
    s.run_step("align_pick")
    assert s.data["phase"]=="pick_aligned" and not s.data["holding"]

def test_no_parent_runtime_imports():
    for p in (ROOT/"loader_app").rglob("*.py"):
        source=p.read_text(encoding="utf-8")
        assert "from app." not in source and "import app." not in source
        assert "from pick_place." not in source and "import pick_place." not in source

def test_recover_after_known_motion_failure(make):
    s=make(); through(s,"detect_pick"); s.piece.pickup.max_iterations=3
    with pytest.raises(ServiceError): s.run_step("align_pick")
    s.piece.pickup.max_iterations=200; s.recover()
    assert s.data["phase"]=="pick_observed" and not s.data["blocked"]
    s.run_step("align_pick")
    assert s.data["phase"]=="pick_aligned"

def test_drift_before_valid_motion_preserves_checkpoint(make):
    s=make(); through(s,"align_pick"); expected=s.data["pose"].copy()
    r=s.robot(); r.move(r.get_tcp_pose().offset_by(Pose(x=5)),speed=10,acc=10,block=True)
    with pytest.raises(ServiceError,match="位姿"): s.run_step("descend_pick")
    assert s.data["pose"]==expected and s.data["phase"]=="pick_aligned"
    assert r.get_tcp_pose().z==expected[2] and not r.outputs

def test_real_preflight_failure_before_robot_enable(make,tmp_path,monkeypatch,usb_video_input):
    data=json.loads((SIM_PROFILE).read_text(encoding="utf-8"))
    data["simulation"]=False; data["calibrated"]=True
    for p in data["pieces"]:
        for key in ["pick_calibration","place_calibration"]:
            p[key]["image_width"], p[key]["image_height"] = 3840, 2160
            p[key]["expected_tcp_offset"]=[0]*6; p[key]["pose_convention_verified"]=True
    profile=tmp_path/"field.json"; write_json(profile,data)
    s=make(mode="real",profile=profile)
    monkeypatch.setattr(s.context,"get_robot",lambda **kw:pytest.fail("预检失败不能连接/使能机械臂"))
    with pytest.raises(CameraError,match="分辨率不一致，实拍 32×24"): s.run_step("move_pick")
    assert s.data["phase"]=="ready"

def test_failed_pose_read_retains_blocked_io_uncertainty(make,monkeypatch):
    s=make(); through(s,"descend_pick"); r=s.robot()
    def io_fail(index,value):
        monkeypatch.setattr(r,"get_tcp_pose",lambda:(_ for _ in ()).throw(ServiceError("读取位姿失败")))
        raise ServiceError("IO 部分失败")
    monkeypatch.setattr(r,"set_digital_output",io_fail)
    with pytest.raises(ServiceError,match="IO 部分失败"): s.run_step("magnet_on")
    stored=json.loads(s.session_path.read_text(encoding="utf-8"))
    assert stored["blocked"] and stored["holding"]=="uncertain"

def test_invalid_actual_pose_is_not_accepted():
    from loader_app.servo import ServoHelpers
    with pytest.raises(ServiceError,match="无效"):
        ServoHelpers.check_pose(Pose(x=float("nan")),Pose())

def test_report_keeps_configuration_without_password(make):
    s=make(); s.run_step("move_pick")
    cfg=json.loads((s.report_dir/"configuration.json").read_text(encoding="utf-8"))
    assert "password" not in cfg["devices"]["robot"]
    assert cfg["profile"]["pieces"][0]["name"]==s.piece.name
