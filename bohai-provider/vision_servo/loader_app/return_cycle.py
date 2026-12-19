"""完成放置前下降后，沿本轮实际去程节点持件返回。"""
from dataclasses import dataclass

from loader_app.core.exceptions import ServiceError
from loader_app.core.types import Pose
from loader_app.profile import vec
from loader_app.putback import release_at_pick


@dataclass(frozen=True)
class MotionStart:
    pose: Pose
    joints: list[float] | None
    speed: float
    acc: float

    def move_to(self, session, robot, *, speed, acc):
        session.context.raise_if_cancelled()
        if self.joints is None:
            robot.move(self.pose, speed=speed, acc=acc, block=True)
        else:
            robot.move_joints(self.joints, speed=speed, acc=acc, block=True)
        session.check_pose(robot.get_tcp_pose(), self.pose)


def return_to_pick(session, moves, lift_count, grasp_pose):
    session.picked()
    if session.data["phase"] != "place_contact" or not 0 < lift_count < len(moves):
        raise ServiceError("缺少完整的取件抬升、搬运和放置记录，无法原路放回")
    contact = moves[0].pose
    lifted = moves[lift_count].pose
    session.check_pose(contact, grasp_pose)
    if not contact.z < lifted.z:
        raise ServiceError("原取件抬升位必须高于抓取接触位")
    robot = session.robot("place", movement=True)
    session.data["active_step"] = "return_to_pick"
    session.record("return_to_pick_started", update_pose=False, target_pose=contact.as_list(),
                   waypoint_count=len(moves), holding=True)
    for move in reversed(moves):
        move.move_to(session, robot, speed=move.speed, acc=move.acc)
    release_pose = release_at_pick(session, robot, expected=grasp_pose)
    # Use the original pickup lift segments to leave the part at rest.
    for index in range(lift_count):
        segment = moves[index]
        moves[index + 1].move_to(session, robot, speed=segment.speed, acc=segment.acc)
    session.data.update(phase="complete", active_step=None, returned=True)
    return {"release_pose": release_pose, "return_pose": robot.get_tcp_pose().as_list()}


def record_motion(moves, pose, joints, speed, acc):
    pose = Pose.from_sequence(vec(pose.as_list(), 6, "返程 TCP 位姿"))
    joints = None if joints is None else vec(joints, 6, "返程关节角").tolist()
    moves.append(MotionStart(pose, joints, speed, acc))
