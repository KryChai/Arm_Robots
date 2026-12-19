"""数据可追溯、失败保留与独立绘图进程的回归测试。"""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from loader_app.telemetry import LEGACY_FIELDS, RunTelemetry
from loader_app.session import ROOT
from plot_servo_run import load_run, summarize
import phase1_pick_uv
import workflow

LAUNCH_PLOTTER = RunTelemetry.launch_plotter


def events(run):
    return [json.loads(line) for line in (run.directory/"events.jsonl").read_text(encoding="utf-8").splitlines()]


def test_flushed_csv_jsonl_and_log_mirror_have_identical_measurements(tmp_path, monkeypatch, capsys):
    audit = []
    monkeypatch.setattr("loader_app.telemetry.append_run_log_line",audit.append)
    run = RunTelemetry(tmp_path,source="virtual",session_id="sample",config={"robot":{"password":"secret","ip":"example"}})
    run.record("pick_servo",iteration=0,phase="pick_position",error_px=np.array([3.,4.]),
        center_uv=[403,304],target_uv=[400,300],pose=[1,2,3,4,5,6],position_threshold_px=1.)
    # The live reader sees data before close, and unavailable values stay empty.
    row=load_run(run.directory)["rows"][-1]
    assert row["error_norm_px"]==5 and np.isnan(row["confidence"])
    assert row["tcp_z_mm"]==3
    run.close("failed","injected failure")
    run.close("reported_success")  # idempotent, failure must not be overwritten
    records=events(run)
    with (run.directory/"samples.csv").open(encoding="utf-8-sig",newline="") as stream:
        rows=list(csv.DictReader(stream))
    assert [int(r["sequence"]) for r in rows]==[r["sequence"] for r in records]
    assert len(audit)==len(records) and "error_px" in audit[1]
    assert "error_px" not in capsys.readouterr().out
    metadata=json.loads((run.directory/"metadata.json").read_text(encoding="utf-8"))
    assert metadata["outcome"]=="failed" and "secret" not in str(metadata)


def test_recording_io_error_preserves_original_failure_and_closes(tmp_path):
    run=RunTelemetry(tmp_path,source="real",session_id="failed")
    run._writer=Mock()
    run._writer.writerow.side_effect=OSError("disk full")
    run.record("motion_completed",actual_pose=[1,2,3,4,5,6])
    run.close("failed","motion error")
    assert events(run)[-1]["event"]=="motion_completed"
    metadata=json.loads((run.directory/"metadata.json").read_text(encoding="utf-8"))
    assert metadata["recording_failed"] and metadata["message"]=="motion error"


def test_reader_ignores_only_unfinished_csv_record(tmp_path):
    run=RunTelemetry(tmp_path,source="virtual",session_id="partial")
    run.close("failed")
    path=run.directory/"samples.csv"
    with path.open("a",encoding="utf-8") as stream:
        stream.write("99,0.1")
    assert len(load_run(run.directory)["rows"])==2
    with path.open("a",encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError,match="损坏"):
        load_run(run.directory)


def test_reader_can_replot_version_one_six_point_data(tmp_path):
    (tmp_path/"metadata.json").write_text('{"schema_version": 1}', encoding="utf-8")
    with (tmp_path/"samples.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=LEGACY_FIELDS)
        writer.writeheader()
        writer.writerow(dict(event="uv_six_point_servo", sequence=1, angle_error_deg=.2))
    row = load_run(tmp_path)["rows"][0]
    assert row["angle_error_deg"] == .2 and np.isnan(row["angle_error_1_deg"])


def test_plot_process_receives_only_paths_and_closes_its_log_handle(tmp_path,monkeypatch):
    run=RunTelemetry(tmp_path,source="virtual",session_id="subprocess")
    launch=Mock()
    monkeypatch.setattr("loader_app.telemetry.subprocess.Popen",launch)
    LAUNCH_PLOTTER(run,live=True,language="en")
    args,kwargs=launch.call_args
    assert args[0][1:]==[str(ROOT/"plot_servo_run.py"),str(run.directory),"--live","--language","en"]
    assert kwargs["stdout"].closed and kwargs["stdout"] is kwargs["stderr"]
    assert kwargs["env"]["PYTHONIOENCODING"]=="utf-8"
    run.close("reported_success")


def test_entrypoint_tees_utf8_stdout_stderr_and_uncaught_traceback(tmp_path):
    script=tmp_path/"example.py"
    script.write_text("from run_logging import enable_run_logging, append_run_log_line\n"
        "import sys\nenable_run_logging(__file__)\nprint('中文终端')\n"
        "print('错误输出',file=sys.stderr)\nappend_run_log_line('[绘图数据] private')\n"
        "raise RuntimeError('测试异常')\n",encoding="utf-8")
    result=subprocess.run([sys.executable,str(script)],capture_output=True,text=True,encoding="utf-8",
        env=dict(os.environ,PYTHONIOENCODING="utf-8",PYTHONPATH=str(ROOT)),timeout=15)
    assert result.returncode!=0 and "private" not in result.stdout
    text=next((tmp_path/"logs").glob("*.log")).read_text(encoding="utf-8")
    assert all(value in text for value in ("中文终端","错误输出","Traceback","测试异常","[绘图数据] private"))


def test_virtual_pick_exports_traceable_control_motion_and_final_reference(tmp_path):
    args=["--mode","virtual","--points","6","--session",str(tmp_path/"session.json"),
        "--output-dir",str(tmp_path/"artifacts"),"--runs-dir",str(tmp_path/"runs"),"--module","pick"]
    assert workflow.main(args)==0
    directory=next(path for path in (tmp_path/"runs").iterdir() if (path/"metadata.json").exists())
    run=load_run(directory)
    kinds={row["event"] for row in run["rows"]}
    assert {"pick_servo","pick_control","pick_aligned","ring_observed","motion_started",
            "motion_completed","magnet_output","pick_uv_artifacts_saved"}<=kinds
    stats=summarize(run)
    assert stats["source"]=="virtual" and stats["phases"]["pick_servo"]["stable_confirmed"]
    records=[json.loads(line) for line in (directory/"events.jsonl").read_text(encoding="utf-8").splitlines()]
    final=next(e for e in records if e["event"]=="pick_uv_artifacts_saved")
    reference=json.loads(Path(final["uv_reference_json"]).read_text(encoding="utf-8"))
    assert final["center_uv"]==reference["ring_center_uv"] and final["pose"]==reference["robot_pose_at_capture"]
    movements=[e for e in records if e["event"]=="motion_completed" and e["motion_kind"]=="servo_xy"]
    assert movements and all(e["actual_pose"]==e["target_pose"] for e in movements)


def test_nonconverged_run_keeps_traceback_metrics_and_failed_outcome(tmp_path,monkeypatch):
    monkeypatch.setattr("parameters.phase1.MAX_ITERATIONS",3)
    assert phase1_pick_uv.main(["--mode","virtual",
        "--runs-dir",str(tmp_path/"runs"),"--output-dir",str(tmp_path/"artifacts")])==1
    directory=next(path for path in (tmp_path/"runs").iterdir() if (path/"metadata.json").exists())
    run=load_run(directory)
    assert run["metadata"]["outcome"]=="failed"
    records=[json.loads(line) for line in (directory/"events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["event"]=="step_failed" for e in records)
    assert any(e["event"]=="run_error" and "Traceback" in e["traceback"] for e in records)
    assert not (directory / "session.json").exists()
    state=json.loads((directory/"report.json").read_text(encoding="utf-8"))
    assert state["blocked"] and state["holding"] is False
