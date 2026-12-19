"""逐次运行的数据记录；不依赖相机、机器人 SDK 或绘图后端。"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import asdict
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np

from run_logging import active_run_log_path, append_run_log_line
from parameters import common as COMMON

SCHEMA_VERSION = 3
POSE_FIELDS = tuple(f"tcp_{axis}" for axis in ("x_mm", "y_mm", "z_mm", "rx_deg", "ry_deg", "rz_deg"))
TARGET_FIELDS = tuple("target_" + field for field in POSE_FIELDS)
LEGACY_FIELDS = ("sequence", "elapsed_s", "timestamp", "phase", "step", "event", "iteration",
          "u_px", "v_px", "target_u_px", "target_v_px", "error_u_px", "error_v_px",
          "error_norm_px", "angle_error_deg", "radius_px", "fit_residual_px", "confidence",
          "stable_count", "spread_px", "effective_gain", "requested_step_mm", "step_limited",
          "dx_mm", "dy_mm", "dyaw_deg", "step_norm_mm", "duration_s",
          "position_threshold_px", "angle_threshold_deg", "stability_threshold_px",
          "hole_count", *POSE_FIELDS, *TARGET_FIELDS)
PAIR_ANGLE_FIELDS = ("angle_error_1_deg", "angle_error_2_deg")
ACTUAL_ACTION_FIELDS = ("actual_dx_mm", "actual_dy_mm", "actual_dyaw_deg")
FIELDS = (*LEGACY_FIELDS, *PAIR_ANGLE_FIELDS, *ACTUAL_ACTION_FIELDS,
          "requested_yaw_deg", "stable_frames_required", "jacobian_condition", "verification_passed")

V2_FIELDS = FIELDS
ARRAY_FIELDS = {"angle_errors_deg_json": "angle_errors_deg", "feature_error_json": "feature_error",
                "jacobian_json": "jacobian_normalized", "hole_errors_px_json": "hole_errors_px"}
FIELDS = (*V2_FIELDS, "controller", "feature_dimension", "frame_timestamp", "hole_rms_px", "hole_max_px",
          "prediction_residual", "update_status", *ARRAY_FIELDS)



def clean(value):
    """JSON 标准数值，并避免在配置快照中保存设备口令。"""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()
                if str(k).lower() not in {"password", "token", "access_token", "authorization"}}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sample_row(event):
    """将嵌套事件展开；无测量值留空，不能用 0 冒充测量。"""
    row = {key: event.get(key) for key in FIELDS}
    for keys, value in ((("u_px", "v_px"), event.get("center_uv")),
                        (("target_u_px", "target_v_px"), event.get("target_uv")),
                        (("error_u_px", "error_v_px"), event.get("error_px")),
                        (("dx_mm", "dy_mm", "dyaw_deg"), event.get("delta_xy_mm", event.get("delta_mm_deg"))),
                        (ACTUAL_ACTION_FIELDS, event.get("actual_delta_mm_deg")),
                        (POSE_FIELDS, event.get("pose", event.get("pose_axis_angle", event.get("actual_pose")))),
                        (TARGET_FIELDS, event.get("target_pose"))):
        if value is not None:
            row.update(zip(keys, value))
    if row["error_u_px"] is not None and row["error_v_px"] is not None:
        row["error_norm_px"] = math.hypot(row["error_u_px"], row["error_v_px"])
    angles = event.get("angle_errors_deg")
    if angles:
        row["angle_error_deg"] = max(map(abs, angles))
        if len(angles) <= len(PAIR_ANGLE_FIELDS):
            row.update(zip(PAIR_ANGLE_FIELDS, angles))
    if row["dx_mm"] is not None and row["dy_mm"] is not None:
        row["step_norm_mm"] = math.hypot(row["dx_mm"], row["dy_mm"])
    for field, source in ARRAY_FIELDS.items():
        value = event.get(source)
        row[field] = json.dumps(clean(value), ensure_ascii=False, allow_nan=False) if value is not None else None
    return {key: int(value) if isinstance(value,bool) else value for key,value in row.items()}


def _timestamped_run_name():
    return f"{datetime.now():%Y%m%d_%H%M%S_%f}_{os.getpid()}"


class RunTelemetry:
    """JSONL/CSV 同序号刷盘，失败时保留已有数据，不改变控制结果。"""
    def __init__(self, root, *, source, session_id, label="baseline", config=None,
                 run_name=None, terminal_log=None):
        self.directory = Path(root) / (run_name or _timestamped_run_name())
        self.directory.mkdir(parents=True, exist_ok=False)
        self._json = (self.directory / "events.jsonl").open("x", encoding="utf-8")
        self._csv = (self.directory / "samples.csv").open("x", newline="", encoding="utf-8-sig")
        self._writer = csv.DictWriter(self._csv, fieldnames=FIELDS)
        self._writer.writeheader()
        self._csv.flush()
        self._start = time.monotonic()
        self._sequence = 0
        self._lock = threading.RLock()
        self._closed = self._disabled = False
        self._mirror_failed = False
        self.metadata = dict(schema_version=SCHEMA_VERSION, run_id=self.directory.name,
            session_id=session_id, source=source, label=label, outcome="running",
            started_at=datetime.now().astimezone().isoformat(), config=clean(config or {}),
            coordinates="image_uv: top-left origin, u right / v down, pixel; TCP: robot base, mm / axis-angle deg",
            sampling="event / feedback samples, not a continuous motion trace; no force / torque measurements")
        if terminal_log is not None:
            self.metadata["terminal_log"] = str(terminal_log)
        _write_json(self.directory / "metadata.json", self.metadata)
        self.record("run_started")
        print(f"[运行数据] {self.directory}", flush=True)

    def record(self, event, **values):
        with self._lock:
            if self._closed or self._disabled:
                return
            try:
                record = clean(dict(values, event=event, sequence=self._sequence,
                    elapsed_s=time.monotonic() - self._start,
                    timestamp=datetime.now().astimezone().isoformat(),
                    run_id=self.directory.name, source=self.metadata["source"],
                    session_id=self.metadata["session_id"]))
                line = json.dumps(record, ensure_ascii=False, allow_nan=False)
                self._json.write(line + "\n")
                self._json.flush()
                self._writer.writerow(sample_row(record))
                self._csv.flush()
                self._sequence += 1
                if not self._mirror_failed:
                    try:
                        append_run_log_line("[绘图数据] " + line)
                    except OSError as exc:
                        self._mirror_failed = True
                        print(f"[运行数据] 文本日志镜像失败，JSONL/CSV 继续保存：{exc}")
            except (OSError, ValueError, TypeError) as exc:
                self._disabled = True
                print(f"[运行数据] 记录失败，已写入的数据保留：{exc}", flush=True)

    def close(self, outcome, message=""):
        with self._lock:
            if self._closed:
                return
            self.record("run_finished", outcome=outcome, message=message)
            self._closed = True
            self.metadata.update(outcome=outcome, message=message, samples=self._sequence,
                elapsed_s=time.monotonic()-self._start, recording_failed=self._disabled,
                run_log_mirror_failed=self._mirror_failed)
            for stream in (self._json, self._csv):
                try:
                    stream.close()
                except OSError as exc:
                    print(f"[运行数据] 关闭数据文件失败：{exc}")
            try:
                _write_json(self.directory / "metadata.json", self.metadata)
            except OSError as exc:
                print(f"[运行数据] 完成信息保存失败，原始数据保留：{exc}")

    def launch_plotter(self, *, live=False, language="zh"):
        """绘图独立进程只读取落盘文件，不接触 SDK，主流程不等它出图。"""
        script = Path(__file__).resolve().parents[1] / "plot_servo_run.py"
        args = [sys.executable, str(script), str(self.directory)]
        if live:
            args += ["--live", "--language", language]
        try:
            with (self.directory / ("viewer.log" if live else "export.log")).open("w", encoding="utf-8") as log:
                process = subprocess.Popen(args, stdout=log, stderr=log,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    env=dict(os.environ,PYTHONIOENCODING="utf-8"))
            print(f"[可视化] {'实时曲线已启动' if live else '后台出图已启动'}：{self.directory / 'figures'}")
            return process
        except OSError as exc:
            print(f"[可视化] 启动失败，原始数据可离线重绘：{exc}")
            return None


def add_telemetry_arguments(parser):
    parser.add_argument("--no-telemetry",action="store_true",help="仅保留终端文本日志，不记录运行数据和绘图")
    parser.add_argument("--no-live-plots", action="store_true", help="不打开实时曲线；仍自动保存并在后台导出图表")
    parser.add_argument("--plot-language", choices=("zh", "en"), default="zh", help="实时曲线语言；离线图始终导出中英文")
    parser.add_argument("--run-label", default="baseline", help="本次参数/算法标签，便于对比")
    parser.add_argument("--runs-dir", type=Path, help="逐次运行数据目录，默认 vision_servo/runs")


def get_run_directory(args):
    root = Path(args.runs_dir or Path(__file__).resolve().parents[1] / "runs").resolve()
    terminal_log = active_run_log_path()
    run_name = terminal_log.stem if terminal_log is not None else _timestamped_run_name()
    return root / run_name


def start_telemetry(session, args, *, run_directory=None):
    session.run_directory = run_directory or get_run_directory(args)
    print(f"[照片] {session.capture_dir}", flush=True)
    if args.no_telemetry:
        return None
    try:
        run = RunTelemetry(session.run_directory.parent, source=session.context.mode.value,
            session_id=session.data["session_id"], run_name=session.run_directory.name,
            terminal_log=active_run_log_path(),
            label=args.run_label, config=dict(profile=asdict(session.config),
                devices=session.context.settings.to_dict(), fingerprint=session.fingerprint,
                session_path=str(session.session_path), session_report=str(session.report_dir),
                controller=str(getattr(session, "POINTS", getattr(args, "points", "pick"))),
                keyframes_only=COMMON.SAVE_KEYFRAMES_ONLY,
                controller_tuning={k: v for k, v in vars(getattr(session, "tuning", {})).items() if k.isupper()}
                    if hasattr(session, "tuning") else {},
                code_sha256={str(path.relative_to(Path(__file__).resolve().parents[1])):
                    hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in [Path(__file__), Path(__file__).resolve().parents[1] / "uv_ring_servo.py"]}))
        session.telemetry = run
        if not args.no_live_plots:
            run.launch_plotter(live=True, language=args.plot_language)
        return run
    except (OSError, ValueError) as exc:
        print(f"[运行数据] 初始化失败：{exc}")
        return None


def finish_telemetry(run, outcome, message=""):
    if run is not None:
        run.close(outcome, message)
        run.launch_plotter()


def record_error(run, error):
    import traceback
    message=f"{type(error).__name__}: {error}"
    if run is not None:
        run.record("run_error",message=message,traceback=traceback.format_exc())
    return message
