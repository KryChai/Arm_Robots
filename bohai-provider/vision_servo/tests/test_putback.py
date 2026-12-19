"""第一阶段取件后原地放回的回归：虚拟机器人 + 合成视觉，不接触真机。"""
import json

import pytest

from loader_app.core.exceptions import ServiceError
from loader_app.core.types import Pose
from loader_app.putback import open_session, plan_put_back, put_back
from loader_app.session import LoaderSession, STEPS, write_json
from parameters.build import default_paths

SIM_PROFILE, DEVICE_SETTINGS = default_paths("virtual", 6)


@pytest.fixture
def session(tmp_path):
    created = LoaderSession(SIM_PROFILE, DEVICE_SETTINGS, tmp_path / "session.json", mode="virtual")
    yield created
    created.close()


def through(target, last):
    for step, *_ in STEPS:
        target.run_step(step)
        if step == last:
            return


def test_put_back_releases_at_pick_height_and_returns_to_lift(session):
    through(session, "lift_pick")
    robot = session.robot()
    start = robot.get_tcp_pose()
    contact_z = session.piece.pick_contact_z_mm

    result = put_back(session)

    assert robot.outputs[session.piece.magnetic_do] is False
    assert session.data["holding"] is False and session.data["returned"] is True
    assert session.data["put_back"]["contact_z_mm"] == pytest.approx(contact_z)
    assert robot.get_tcp_pose().as_list() == pytest.approx(start.as_list())
    assert min(pose.z for pose in robot.trajectory) == pytest.approx(contact_z)
    assert result["return_pose"] == pytest.approx(start.as_list())
    stored = json.loads(session.session_path.read_text(encoding="utf-8"))
    assert stored["returned"] is True and stored["holding"] is False and not stored["blocked"]
    assert [e["event"] for e in stored["events"]][-1] == "putback_completed"


def test_put_back_requires_completed_pick(session):
    with pytest.raises(ServiceError, match="holding_lifted"):
        put_back(session)


def test_put_back_refuses_uncertain_holding(session):
    through(session, "lift_pick")
    session.data["holding"] = "uncertain"
    session.save()
    with pytest.raises(ServiceError, match="不明确"):
        put_back(session)


def test_put_back_rejects_pose_drift_before_any_motion(session):
    through(session, "lift_pick")
    robot = session.robot()
    robot.move(robot.get_tcp_pose().offset_by(Pose(x=5)), speed=10, acc=10, block=True)
    with pytest.raises(ServiceError, match="位姿"):
        put_back(session)
    assert robot.outputs[session.piece.magnetic_do] is True
    assert session.data["holding"] is True


def test_put_back_blocks_session_when_magnet_io_fails(session, monkeypatch):
    through(session, "lift_pick")
    robot = session.robot()

    def fail(index, value):
        raise ServiceError("IO 中途失败")

    monkeypatch.setattr(robot, "set_digital_output", fail)
    with pytest.raises(ServiceError, match="IO 中途失败"):
        put_back(session)
    assert session.data["blocked"] is True and session.data["holding"] == "uncertain"
    restarted = open_session(session.session_path, mode="virtual", points=6)
    try:
        assert restarted.data["blocked"] is True
        with pytest.raises(ServiceError, match="中断"):
            put_back(restarted)
    finally:
        restarted.close()


def test_plan_put_back_reports_targets_without_moving(session):
    through(session, "lift_pick")
    plan = plan_put_back(session)
    assert plan["contact_z"] == pytest.approx(session.piece.pick_contact_z_mm)
    assert plan["level"].z == pytest.approx(session.data["pose"][2])
    assert [plan["level"].x, plan["level"].y] == pytest.approx(session.data["pick_aligned_pose"][:2])


def test_open_session_rejects_missing_file(tmp_path):
    with pytest.raises(Exception, match="不存在"):
        open_session(tmp_path / "missing.json", mode="virtual")
