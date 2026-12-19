"""四点/六点/全部孔 UV 全流程和分步调度；控制算法由各阶段原模块实现。"""
from __future__ import annotations

if __name__ == "__main__":
    from run_logging import enable_run_logging
    enable_run_logging(__file__)

import argparse
import signal
from contextlib import nullcontext
from pathlib import Path

from parameters import common as COMMON, four_point, six_point, all_holes
from parameters.build import add_position_preset_arguments, parse_points, default_paths, workspace
from loader_app.core.exceptions import ServiceError
from loader_app.core.types import Pose
from loader_app.return_cycle import record_motion, return_to_pick
from loader_app.session import ALL_ACTIONS, MODULES, ROOT, STEPS, LoaderSession
from loader_app.telemetry import (add_telemetry_arguments, finish_telemetry, get_run_directory,
                                  record_error, start_telemetry)
from loader_app.pick_workflow import save_uv_reference
from phase2_four_point import UVFourPointSession
from phase2_six_point import UVSixPointSession
from phase2_all_holes import UVAllHolesSession

PICK_STEPS = {step[0] for step in STEPS[:6]}
PLACE_STEPS = {step[0] for step in STEPS[6:]}
RETURN_OUTBOUND_STEPS = [step for step, _, _, _ in STEPS[:10]]


class WorkflowRunner:
    """在取件与 UV 放置模块间切换设备上下文，共用持久化会话。"""

    def __init__(self, args):
        self.args = args
        self.session = None
        self.stage = None
        self.cancelled = False
        self.telemetry = None
        self.motion_observer = None
        self.select("pick")

    def _new_session(self, stage):
        options = dict(
            mode=self.args.mode, piece_name=self.args.piece,
            log_callback=lambda level, message: print(f"[{level}] {message}"),
        )
        from loader_app.auto_level.config import resolve_auto_level_options
        options["auto_level"] = resolve_auto_level_options(self.args)
        controller = LoaderSession
        if stage == "place":
            controller = {4: UVFourPointSession, 6: UVSixPointSession, "all": UVAllHolesSession}[self.args.points]
            options["reference_path"] = self.args.reference
            options["save_plot"] = self.args.save_plot
        return controller(
            self.args.profile, self.args.settings, self.args.session, **options
        )

    def select(self, stage):
        if stage != self.stage:
            run_directory = self.session.run_directory if self.session is not None else None
            self.close()
            self.session = self._new_session(stage)
            self.session.telemetry = self.telemetry
            self.session.run_directory = run_directory
            self.session.return_cycles_enabled = bool(getattr(self.args, "return_cycles", None))
            self.stage = stage
            if self.cancelled:
                self.session.context.request_cancel()
        return self.session

    def cancel(self):
        self.cancelled = True
        if self.session:
            self.session.context.request_cancel()

    def validate(self, steps):
        # 配置检查只构造上下文，不连接设备，也不要求第一阶段产物已生成。
        for stage, codes in (("pick", PICK_STEPS | {"capture_pick", "pose"}),
                             ("place", PLACE_STEPS | {"capture_base"})):
            selected = [step for step in steps if step in codes]
            if selected:
                checker = self._new_session(stage)
                try:
                    for step in selected:
                        checker.validate_step(step)
                finally:
                    checker.close()

    def run_step(self, step, *, locked=False):
        if step == "pose":
            stage = "place" if self.session.data["phase"] in {
                "holding_lifted", "above_base", "base_observed", "place_aligned",
                "place_contact", "released", "released_lifted", "complete",
            } else "pick"
        else:
            stage = "pick" if step in PICK_STEPS or step == "capture_pick" else "place"
        session = self.select(stage)
        session.motion_observer = self.motion_observer
        with (nullcontext() if locked else session.exclusive()):
            if stage == "place" and step in PLACE_STEPS:
                stored = session.data.get("uv_servo_points")
                if stored is not None and stored != self.args.points:
                    raise ServiceError("该会话已选择另一种 UV 伺服，请为另一种算法创建新会话")
                if session.data["phase"] not in {"released", "released_lifted", "complete"}:
                    session.picked()  # 先确认磁吸与持件几何，不能等到设备使能后再拒绝。
                    session.load_uv_reference(self.args.reference)
            if step == "descend_pick" and session.data["phase"] == "pick_aligned" \
                    and not session.data["blocked"]:
                # 导出和下降共用互斥锁，不能在下降后补采图像参考。
                session.context.raise_if_cancelled()
                session.validate_step(step)
                robot = session.robot("pick")
                session.check_pose(robot.get_tcp_pose(), Pose.from_sequence(session.data["pose"]))
                save_uv_reference(session, self.args.output_dir, locked=True)
            return session._run_step(step)

    def run_return_cycles(self, count):
        self.validate(RETURN_OUTBOUND_STEPS)
        initial_id = self.session.data["session_id"]
        # Keep the same file lock across pick/place controller handoffs and all cycles.
        with self.session.exclusive():
            data = self.session.data
            if (data["phase"] != "ready" or data["holding"] is not False
                    or data["blocked"] or data.get("return_cycles")):
                raise ServiceError("往返试验需要未开始的空载会话，请使用新的会话文件")
            if not self.session.session_path.exists():
                data["session_id"] = initial_id
            batch = {"requested": count, "completed": 0, "results": []}
            data["return_cycles"] = batch
            try:
                for number in range(1, count + 1):
                    session = self.select("pick")
                    session.context.raise_if_cancelled()
                    if number > 1:
                        previous = session.data
                        session.data = session.initial_data()
                        for key in ("session_id", "pose", "outputs", "payload", "events", "tool_tcp_offset"):
                            if key in previous:
                                session.data[key] = previous[key]
                        session.data["return_cycles"] = batch
                    session.record("return_cycle_started", update_pose=False, cycle=number, total=count)
                    moves = []
                    lift_count = 0
                    grasp_pose = None

                    def save_motion(pose, joints, speed, acc):
                        self.session.context.raise_if_cancelled()
                        record_motion(moves, pose, joints, speed, acc)

                    for step in RETURN_OUTBOUND_STEPS:
                        self.run_step(step, locked=True)
                        if step == "magnet_on":
                            grasp_pose = Pose.from_sequence(self.session.data["pose"])
                            self.motion_observer = save_motion
                        if step == "lift_pick":
                            lift_count = len(moves)
                    session = self.session
                    self.motion_observer = session.motion_observer = None
                    destination_pose = session.data["pose"]
                    session.record("return_cycle_destination_reached", cycle=number,
                                   holding=True, pose=destination_pose, update_pose=False)
                    result = return_to_pick(session, moves, lift_count, grasp_pose)
                    batch = session.data["return_cycles"]
                    batch["completed"] = number
                    batch["results"].append({"cycle": number, **result,
                        "uv_reference_json": session.data["pick_uv_reference"]["reference_json"],
                        "destination_pose": destination_pose})
                    session.record("return_cycle_completed", cycle=number, total=count, **result)
                    print(f"[OK] 往返 {number}/{count}，工件已放回抓取位置")
            except BaseException as exc:
                session = self.session
                if session is not None:
                    session.data.update(blocked=True, error=str(exc))
                    try:
                        session.cancel()
                    except Exception as stop_error:
                        session.context.log(f"停止失败：{stop_error}", level="ERROR")
                    try:
                        session.record("return_cycle_failed", error=str(exc), holding=session.data["holding"])
                    except Exception as checkpoint_error:
                        session.context.log(f"保存往返中断状态失败：{checkpoint_error}", level="ERROR")
                raise

    def run(self, module=None):
        if module:
            phase = self.session.data["phase"]
            codes = MODULES[module]["steps"]
            if phase == MODULES[module]["end"] or phase == "complete":
                return phase
            allowed = {before for step, _, before, _ in STEPS if step in codes}
            if phase not in allowed:
                raise ServiceError(f"当前阶段 {phase} 无法执行 {module} 模块")
        else:
            codes = [step[0] for step in STEPS]
        self.validate(codes)
        while self.session.next_step in codes:
            self.run_step(self.session.next_step)
            if getattr(self.args, "cycle_return", False) and self.session.data["phase"] == "place_contact":
                from loader_app.putback import return_without_place
                return_without_place(self.session)
                break
        return self.session.data["phase"]

    def close(self):
        if self.session is not None:
            self.session.close()
            self.session = None
        self.stage = None


def main(argv=None, *, default_all=False):
    parser = argparse.ArgumentParser(description="四点/六点/全部孔 UV 视觉伺服取放全流程与分步入口")
    parser.add_argument("--points", type=parse_points, choices=(4, 6, "all"), default=COMMON.DEFAULT_POINTS)
    parser.add_argument("--mode", choices=("real", "virtual"), default=COMMON.DEFAULT_MODE)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--settings", type=Path, default=None)
    parser.add_argument("--session", type=Path)
    parser.add_argument("--piece", default=COMMON.PIECE_NAME)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output-dir", type=Path, help="最终 UV 参考输出目录，默认使用本次运行的 captures 目录")
    parser.add_argument("--save-plot", action=argparse.BooleanOptionalAction, default=None,
                        help="虚拟模式保存关键帧 PNG 文件，--no-save-plot 关闭")
    parser.add_argument("--check", action="store_true", help="只检查配置，不连接设备")
    parser.add_argument("--return-cycles", type=int, metavar="N",
                        help="到达底座放置高度后保持磁吸，原路返回抓取位置释放，重复 N 次")
    from loader_app.auto_level.config import add_arguments
    add_arguments(parser)
    add_telemetry_arguments(parser)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--all", action="store_true", help="执行当前检查点之后的全部步骤")
    action.add_argument("--module", choices=("pick", "place"))
    action.add_argument("--step", choices=ALL_ACTIONS)
    action.add_argument("--next", action="store_true")
    action.add_argument("--status", action="store_true")
    action.add_argument("--recover", action="store_true")
    action.add_argument("--list-steps", action="store_true")
    parser.add_argument("--cycle-return", action="store_true",
                        help="测试用：下降到放置高度后不释放磁吸，直接搬回取件原位释放并抬回取件高度")
    add_position_preset_arguments(parser)
    args = parser.parse_args(argv)
    if args.return_cycles is not None:
        if args.return_cycles < 1:
            parser.error("--return-cycles 必须为正整数")
        if any((args.module, args.step, args.next, args.status, args.recover, args.list_steps, args.reference)):
            parser.error("--return-cycles 仅用于全流程，每轮从取件重新生成 UV 参考")
    if args.save_plot is None:
        args.save_plot = {4: four_point, 6: six_point, "all": all_holes}[args.points].SAVE_PLOT
    if args.list_steps:
        for code, label, before, after in STEPS:
            if code == "align_place":
                label = f"09 {'全部孔' if args.points == 'all' else str(args.points) + '点'} UV 视觉伺服对齐"
            print(f"{code:16} {label} ({before} → {after})")
        print("诊断：capture_pick、capture_base、pose")
        return 0
    if not any((args.all, args.module, args.step, args.next, args.status, args.recover,
                args.check, default_all, args.return_cycles)):
        parser.print_help()
        return 0
    generated_profile, generated_settings = default_paths(
        args.mode, args.points, position_preset=args.position_preset,
    )
    args.profile = args.profile or generated_profile
    args.settings = args.settings or generated_settings
    run_directory = get_run_directory(args) if args.return_cycles else None
    args.session = args.session or (run_directory / "session.json" if run_directory else
                                    workspace() / COMMON.DEFAULT_SESSION_FILENAME)
    runner = None
    run = None
    outcome, message = "failed", ""
    previous_handler = None
    try:
        runner = WorkflowRunner(args)
        if not (args.check or args.status):
            run = start_telemetry(runner.session, args, run_directory=run_directory)
            runner.telemetry = run
        previous_handler = signal.signal(signal.SIGINT, lambda *_: runner.cancel())
        if args.check:
            if args.return_cycles:
                codes = RETURN_OUTBOUND_STEPS
            else:
                codes = [args.step] if args.step else MODULES[args.module]["steps"] \
                    if args.module else [step[0] for step in STEPS]
            runner.validate(codes)
            print("[OK] 配置检查通过，未连接设备")
            return 0
        if args.status:
            print(f"阶段={runner.session.data['phase']}；持件={runner.session.data['holding']}；"
                  f"下一步={runner.session.next_step}；会话={args.session}")
            return 0
        if args.recover:
            runner.session.recover()
            print(f"[OK] 已恢复检查点：{runner.session.data['phase']}")
            outcome = "reported_success"
            return 0
        if args.return_cycles:
            runner.run_return_cycles(args.return_cycles)
        elif args.step or args.next:
            step = args.step or runner.session.next_step
            if step:
                runner.run_step(step)
        else:
            runner.run(args.module)
        print(f"[OK] {'全部孔' if args.points == 'all' else str(args.points) + '点'} UV 流程当前阶段：{runner.session.data['phase']}；"
              f"报告：{runner.session.report_dir / 'report.json'}")
        outcome = "reported_success"
        return 0
    except Exception as exc:
        message = record_error(run,exc)
        print(f"[错误] 流程中止：{exc}")
        return 1
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGINT, previous_handler)
        try:
            if runner is not None:
                runner.close()
        finally:
            finish_telemetry(run,outcome,message)


if __name__ == "__main__":
    raise SystemExit(main())
