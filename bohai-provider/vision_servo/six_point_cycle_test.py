"""六点 UV 全流程循环测试入口。

每个循环以子进程执行 run_full_pipeline.py --cycle-return：
取件 → 搬运 → 底座识别 → UV 六点对齐 → 下降到放置高度 → 不释放磁吸，
直接抬起并搬回取件对中位 → 下降到取件接触高度释放 → 抬回取件高度。
每次循环自动使用新的会话文件和新的运行日志目录
（runs/run_full_pipeline_<时间>_<PID>/、logs/run_full_pipeline_<时间>_<PID>.log）。
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PIPELINE = ROOT / "run_full_pipeline.py"


def new_session_path(workspace: Path, cycle: int, points: str) -> Path:
    workspace.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"cycle-{points}pt-{stamp}-c{cycle:03d}"
    base = workspace / name
    path = base.with_suffix(".json")
    suffix = 2
    while path.exists() or path.with_name(path.name + ".lock").exists():
        path = base.with_name(f"{base.name}-{suffix}").with_suffix(".json")
        suffix += 1
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="六点 UV 全流程循环测试：放置前不释放，搬回原位释放")
    parser.add_argument("--cycles", type=int, default=0, help="循环次数；0 表示持续循环直到 Ctrl+C")
    parser.add_argument("--points", choices=("4", "6"), default="6", help="伺服点位模式：6 为六点，4 为四点")
    parser.add_argument("--mode", choices=("real", "virtual"), default="virtual", help="运行模式")
    parser.add_argument("--workspace", type=Path, default=ROOT / "workspace",
                        help="会话文件所在目录，每轮自动新建会话")
    parser.add_argument("--live-plots", action="store_true", help="每轮打开实时曲线窗口（默认只后台出图）")
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument("--test", dest="position_preset", action="store_const", const="test",
                        help="使用已保存的当前盖板工件位置参数测试")
    preset.add_argument("--provider", dest="position_preset", action="store_const", const="provider",
                        help="使用实际工位上料参数测试（抓取同当前，放置参数待现场提供）")
    parser.add_argument("--auto-level", action="store_true", help="启用自动调平（透传给全流程）")
    parser.add_argument("--level-config", type=Path, help="自动调平 JSON 配置（需同时使用 --auto-level）")
    parser.add_argument("--focus-learning", action="store_true", help="启用对焦学习（需 --auto-level）")
    args = parser.parse_args(argv)
    if args.cycles < 0:
        parser.error("--cycles 不能小于 0")
    if args.level_config and not args.auto_level:
        parser.error("--level-config 需要 --auto-level")
    if args.focus_learning and not args.auto_level:
        parser.error("--focus-learning 需要 --auto-level")

    workspace = args.workspace.expanduser().resolve()
    cycle = 0
    while args.cycles == 0 or cycle < args.cycles:
        cycle += 1
        session_path = new_session_path(workspace, cycle, args.points)
        command = [
            sys.executable, str(PIPELINE),
            "--mode", args.mode, "--points", args.points,
            "--session", str(session_path), "--cycle-return",
        ]
        if not args.live_plots:
            command.append("--no-live-plots")
        if args.position_preset:
            command.append(f"--{args.position_preset}")
        if args.auto_level:
            command.append("--auto-level")
        if args.level_config:
            command.extend(["--level-config", str(args.level_config.expanduser().resolve())])
        if args.focus_learning:
            command.append("--focus-learning")
        print(f"\n===== 第 {cycle} 轮开始；会话：{session_path} =====", flush=True)
        process = subprocess.Popen(command, cwd=ROOT)
        interrupted = False
        try:
            returncode = process.wait()
        except KeyboardInterrupt:
            interrupted = True
            print("\n收到中断，等待当前循环安全停止（再次 Ctrl+C 强制终止）……", flush=True)
            try:
                returncode = process.wait(timeout=120)
            except (KeyboardInterrupt, subprocess.TimeoutExpired):
                process.terminate()
                returncode = process.wait()
        if interrupted:
            print(f"[中断] 第 {cycle} 轮已停止；会话：{session_path}", flush=True)
            return 130
        if returncode != 0:
            print(f"[失败] 第 {cycle} 轮退出码 {returncode}，循环停止；请检查现场与会话：{session_path}",
                  flush=True)
            return returncode
        print(f"[完成] 第 {cycle} 轮完成（未放置，已搬回取件原位释放）", flush=True)

    print(f"[完成] 共执行 {cycle} 轮循环", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
