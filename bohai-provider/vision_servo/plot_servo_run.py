"""实时曲线与离线中英文报告；只读运行文件，不导入设备 SDK。

    python plot_servo_run.py runs/<运行目录>
    python plot_servo_run.py runs/<运行目录> --live
    python plot_servo_run.py runs/<运行目录> --compare runs/<另一目录>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

from loader_app.telemetry import FIELDS, LEGACY_FIELDS, V2_FIELDS, ARRAY_FIELDS, PAIR_ANGLE_FIELDS, SCHEMA_VERSION

VISION = ("pick_servo", "uv_four_point_servo", "uv_six_point_servo", "uv_all_holes_servo")
CONTROL = ("pick_control", "uv_four_point_control", "uv_six_point_control", "uv_all_holes_control")
SIX_VERIFY = "uv_six_point_verify"
VERIFY = tuple(event.replace("servo", "verify") for event in VISION[1:])
SIX_PANELS = ("yaw", "stable_frames", "jacobian", "holes")
TEXT_FIELDS = {"timestamp", "phase", "step", "event", "controller", "update_status", *ARRAY_FIELDS}
PANELS = ("error", "error_uv", "center_uv", "correction", "gain", "quality", "stability", "timing", "tcp_xyz", "tcp_orientation", "tcp_xy")
LABELS = {
    "holes": ("All-hole residuals", "全部孔位残差"),
    "error": ("Center error", "圆心误差"), "error_uv": ("U / V error", "U / V 误差"),
    "center_uv": ("Ring center / target", "圆心与目标像素坐标"),
    "correction": ("Selected XY correction", "XY 控制增量"), "gain": ("Effective gain", "控制增益"),
    "quality": ("Circle fit residual", "圆拟合最大径向残差"),
    "stability": ("Center scatter", "稳定窗口圆心散布"),
    "timing": ("Operation duration", "各环节耗时"), "tcp_xyz": ("TCP position", "TCP 位置"),
    "tcp_orientation": ("TCP axis-angle orientation", "TCP 轴角姿态"),
    "tcp_xy": ("TCP XY trajectory", "TCP XY 轨迹"), "angle": ("Paired-hole angle error", "对应孔角度误差"),
    "yaw": ("Yaw correction", "Yaw 控制增量"), "stable_frames": ("Consecutive stable frames", "连续稳定帧"),
    "jacobian": ("Normalized Jacobian condition number", "归一化雅可比条件数"),
}


def label(key, language):
    return LABELS[key][language == "zh"]


def has_six_point_data(run):
    return any(row["event"] in (*VISION[1:], *VERIFY) for row in run["rows"])


def load_run(path):
    directory = Path(path)
    if directory.is_file():
        directory = directory.parent
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    fields = {1: LEGACY_FIELDS, 2: V2_FIELDS, SCHEMA_VERSION: FIELDS}.get(metadata.get("schema_version"))
    if fields is None:
        raise ValueError("不支持的运行数据版本")
    text = (directory / "samples.csv").read_text(encoding="utf-8-sig")
    if not text.endswith("\n"):
        text = text[:text.rfind("\n")+1]  # Live reader ignores only an unfinished final line.
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames != list(fields):
        raise ValueError("CSV 字段与数据版本不一致")
    rows = []
    for raw in reader:
        if None in raw or any(value is None for value in raw.values()):
            raise ValueError("CSV 存在损坏的完整记录")
        row = {key: value if key in TEXT_FIELDS else float(value) if value else math.nan for key, value in raw.items()}
        if any(not math.isfinite(value) for key, value in row.items() if key not in TEXT_FIELDS and raw[key]):
            raise ValueError("CSV 存在非有限数值")
        for field in FIELDS[len(fields):]:
            row[field] = "" if field in TEXT_FIELDS else math.nan
        rows.append(row)
    return dict(directory=directory, metadata=metadata, rows=rows)


def summarize(run):
    rows = run["rows"]
    phases = {}
    for event in VISION:
        observations = [r for r in rows if r["event"] == event]
        if observations:
            last = observations[-1]
            phase = phases[event] = dict(observations=len(observations), iterations=int(last["iteration"])+1,
                final_error_px=last["error_norm_px"], position_threshold_px=last["position_threshold_px"],
                stable_confirmed=any(r["event"] == event.replace("servo", "aligned") for r in rows))
            if event != VISION[0]:
                phase.update(final_angle_error_deg=last["angle_error_deg"], angle_threshold_deg=last["angle_threshold_deg"])
            if event != VISION[0]:
                phase["final_hole_angles_deg"] = json.loads(last.get("angle_errors_deg_json") or "null") or [
                    last[field] for field in PAIR_ANGLE_FIELDS if math.isfinite(last[field])]
                phase["final_hole_rms_px"] = last.get("hole_rms_px")
                phase["final_hole_max_px"] = last.get("hole_max_px")
    return dict(label=run["metadata"]["label"], source=run["metadata"]["source"],
        outcome=run["metadata"]["outcome"], elapsed_s=run["metadata"].get("elapsed_s"), phases=phases,
        detection_failures=sum(r["event"] == "detection_failed" for r in rows),
        limited_steps=sum(r["event"] in CONTROL and r["step_limited"] == 1 for r in rows),
        placement_verification=[dict(event=r["event"], sequence=int(r["sequence"]),
            passed=r["verification_passed"] == 1, error_px=r["error_norm_px"],
            angle_errors_deg=json.loads(r.get("angle_errors_deg_json") or "null"))
            for r in rows if r["event"] in VERIFY],
        six_point_verification=[dict(sequence=int(r["sequence"]), passed=r["verification_passed"] == 1,
            error_px=r["error_norm_px"], max_angle_error_deg=r["angle_error_deg"])
            for r in rows if r["event"] == SIX_VERIFY],
        step_durations=[dict(step=r["step"], duration_s=r["duration_s"]) for r in rows if r["event"] == "step_completed"],
        note="事件/反馈采样；轨迹不是连续运动采样；姿态为轴角，不是欧拉角；未记录力矩。")


def configure_style(language):
    import matplotlib as mpl
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif":
        ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"] if language == "zh" else ["DejaVu Sans"],
        "axes.unicode_minus": False, "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.grid": True, "grid.alpha": .22, "font.size": 10})


def draw_panel(ax, run, panel, language="zh", x_axis="time"):
    rows = run["rows"]
    x_key = "elapsed_s" if x_axis == "time" else "sequence"
    def lines(selected, fields, names=None, **kwargs):
        for field, name in zip(fields, names or fields):
            points = [(r[x_key], r[field]) for r in selected if math.isfinite(r[field])]
            if points:
                xs, ys = zip(*points)
                ax.plot(xs, ys, marker=".", markersize=3, label=name, **kwargs)

    vision = [r for r in rows if r["event"] in VISION]
    controls = [r for r in rows if r["event"] in CONTROL]
    verification = [r for r in rows if r["event"] in VERIFY]
    if panel in ("error", "error_uv", "center_uv"):
        for event in VISION:
            selected = [r for r in vision if r["event"] == event]
            if panel == "error":
                lines(selected, ["error_norm_px"], [event])
                lines(selected, ["position_threshold_px"], [event+" limit"], linestyle="--", alpha=.6)
            elif panel == "error_uv":
                lines(selected, ["error_u_px", "error_v_px"], [event+" ΔU", event+" ΔV"])
            else:
                lines(selected, ["u_px", "v_px", "target_u_px", "target_v_px"])
        if panel == "error":
            lines(verification, ["error_norm_px"], ["下降前复核" if language == "zh" else "Pre-descent check"])
        ax.set_ylabel("px")
    elif panel == "angle":
        for event in VISION[1:]:
            selected = [r for r in vision if r["event"] == event]
            lines(selected, ["angle_error_deg"], [event + " max |θ|"])
            lines(selected, ["angle_threshold_deg"], ["阈值" if language == "zh" else "Limit"], linestyle=":")
            angular_rows = [(r, json.loads(r.get("angle_errors_deg_json") or "null")) for r in selected]
            count = max((len(a) for _, a in angular_rows if a is not None), default=0)
            if count:
                for index in range(count):
                    data = [(r[x_key], a[index]) for r, a in angular_rows if a and len(a) > index]
                    if data:
                        ax.plot(*zip(*data), label=f"H{index+1:02d}", alpha=.6)
            elif event == "uv_six_point_servo":
                lines(selected, PAIR_ANGLE_FIELDS)
        lines(verification, ["angle_error_deg"], ["下降前复核" if language == "zh" else "Pre-descent check"])
        ax.set_ylabel("deg")
    elif panel == "correction":
        for event in CONTROL:
            selected = [r for r in controls if r["event"] == event]
            lines(selected, ["dx_mm", "dy_mm"], [event+" ΔX", event+" ΔY"])
        limited = [r for r in controls if r["step_limited"] == 1]
        if limited:
            ax.scatter([r[x_key] for r in limited], [r["step_norm_mm"] for r in limited], marker="x", color="red", label="limited norm")
        ax.set_ylabel("mm")
    elif panel == "gain":
        lines(controls, ["effective_gain"])
    elif panel == "yaw":
        lines(controls, ["requested_yaw_deg", "dyaw_deg"],
              ["限幅前", "指令"] if language == "zh" else ["Requested", "Commanded"])
        lines(rows, ["actual_dyaw_deg"], ["实测" if language == "zh" else "Measured"])
        ax.set_ylabel("deg")
    elif panel == "stable_frames":
        selected = [r for r in vision if r["event"] in VISION[1:]]
        lines(selected, ["stable_count"], ["对齐" if language == "zh" else "Alignment"])
        lines(verification, ["stable_count"], ["下降前复核" if language == "zh" else "Pre-descent check"])
        lines(selected + verification, ["stable_frames_required"], ["要求" if language == "zh" else "Required"], linestyle="--")
    elif panel == "jacobian":
        lines(rows, ["jacobian_condition"], ["条件数" if language == "zh" else "Condition number"])
        if ax.lines:
            ax.set_yscale("log")
    elif panel == "holes":
        lines(vision, ["hole_rms_px", "hole_max_px"], ["RMS", "Max"])
        ax.set_ylabel("px")
    elif panel == "quality":
        lines([r for r in rows if r["event"] == "ring_observed"], ["fit_residual_px"])
        ax.set_ylabel("px")
    elif panel == "stability":
        lines(vision, ["spread_px", "stability_threshold_px"])
        ax.set_ylabel("px")
    elif panel == "timing":
        for event in ("ring_observed", "motion_completed", "step_completed"):
            lines([r for r in rows if r["event"] == event], ["duration_s"], [event])
        ax.set_ylabel("s")
    elif panel in ("tcp_xyz", "tcp_orientation"):
        axes = ("x_mm", "y_mm", "z_mm") if panel == "tcp_xyz" else ("rx_deg", "ry_deg", "rz_deg")
        for axis in axes:
            lines(rows, ["tcp_"+axis], [axis])
            lines([r for r in rows if r["event"] == "motion_started"], ["target_tcp_"+axis], ["target "+axis], linestyle="--", alpha=.45)
        ax.set_ylabel("mm" if panel == "tcp_xyz" else "deg (axis-angle)")
    elif panel == "tcp_xy":
        actual = [r for r in rows if math.isfinite(r["tcp_x_mm"]) and math.isfinite(r["tcp_y_mm"])]
        if actual:
            ax.plot([r["tcp_x_mm"] for r in actual], [r["tcp_y_mm"] for r in actual], ".-", label="TCP")
            ax.scatter(actual[0]["tcp_x_mm"], actual[0]["tcp_y_mm"], label="start", marker="o")
            ax.scatter(actual[-1]["tcp_x_mm"], actual[-1]["tcp_y_mm"], label="end", marker="x")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
    ax.set_title(label(panel, language))
    if panel != "tcp_xy":
        ax.set_xlabel(("运行时间 (s)" if language == "zh" else "Elapsed time (s)") if x_axis == "time"
                      else ("记录序号" if language == "zh" else "Sample sequence"))
    handles, names = ax.get_legend_handles_labels()
    if handles:
        ax.legend(dict(zip(names, handles)).values(), dict(zip(names, handles)).keys(), fontsize=7)
    else:
        ax.text(.5, .5, "暂无数据" if language == "zh" else "No samples", transform=ax.transAxes, ha="center")


def _save(fig, path):
    files = []
    path.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        output = path.with_suffix("."+extension)
        fig.savefig(output, dpi=150, bbox_inches="tight")
        files.append(output)
    return files


def export_run(run, output=None, x_axis="time"):
    import matplotlib
    import matplotlib.pyplot as plt
    from loader_app.telemetry import clean
    directory = Path(output) if output else run["directory"] / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    six_panels = SIX_PANELS if has_six_point_data(run) else ()
    servo_panels = PANELS[:8] + ("angle",) + six_panels
    robot_panels = PANELS[8:]
    panels = servo_panels + robot_panels
    for language in ("en", "zh"):
        configure_style(language)
        for name, selected in (("overview", panels), ("servo", servo_panels), ("robot", robot_panels)):
            columns = 3
            nrows = math.ceil(len(selected)/columns)
            fig, axes = plt.subplots(nrows, columns, figsize=(5*columns, 3.8*nrows), squeeze=False)
            try:
                for ax, panel in zip(axes.flat, selected):
                    draw_panel(ax, run, panel, language, x_axis)
                for ax in list(axes.flat)[len(selected):]:
                    ax.set_visible(False)
                meta = run["metadata"]
                fig.suptitle(f"{meta['label']} | {meta['source']} | {meta['outcome']} | {meta['run_id']}")
                fig.tight_layout(rect=(0, 0, 1, .97))
                files.extend(_save(fig, directory / language / name))
            finally:
                plt.close(fig)
        for panel in panels:
            fig, ax = plt.subplots(figsize=(8, 5))
            try:
                draw_panel(ax, run, panel, language, x_axis)
                fig.tight_layout()
                files.extend(_save(fig, directory / language / "panels" / panel))
            finally:
                plt.close(fig)
    (directory / "summary.json").write_text(json.dumps(clean(summarize(run)), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    sources = {}
    for name in ("samples.csv", "events.jsonl", "metadata.json"):
        sources[name] = hashlib.sha256((run["directory"] / name).read_bytes()).hexdigest()
    manifest = dict(languages=["en", "zh"], formats=["png", "pdf", "svg"], x_axis=x_axis,
        run_id=run["metadata"]["run_id"], source_sha256=sources, samples=len(run["rows"]),
        telemetry_schema_version=run["metadata"]["schema_version"], matplotlib_version=matplotlib.__version__,
        plotter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        files=[str(path.relative_to(directory)).replace("\\", "/") for path in files])
    (directory / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[可视化] 中英文总览、伺服、机器人与独立指标图已导出：{directory}")
    return directory


def export_comparison(runs, output, x_axis="time"):
    import matplotlib.pyplot as plt
    from loader_app.telemetry import clean
    output = Path(output)
    files = []
    specs = [(VISION[:1], "error_norm_px", "px", ("Pickup error", "取件误差")),
             (VISION[1:], "error_norm_px", "px", ("Placement error", "放置误差")),
             (VISION[1:], "angle_error_deg", "deg", ("Maximum angle error", "最大孔角误差")),
             (VISION[1:], "hole_rms_px", "px", ("All-hole RMS", "全部孔位 RMS")),
             (VISION[1:], "hole_max_px", "px", ("Maximum hole error", "最大孔位误差")),
             (CONTROL, "step_norm_mm", "mm", ("XY correction norm", "XY 步长"))]
    for language in ("en", "zh"):
        configure_style(language)
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        try:
            for ax, (events, field, unit, titles) in zip(axes.flat, specs):
                for run in runs:
                    rows = [r for r in run["rows"] if r["event"] in events and math.isfinite(r[field])]
                    if rows:
                        ax.plot([r["elapsed_s" if x_axis == "time" else "sequence"] for r in rows],
                                [r[field] for r in rows], ".-", label=run["metadata"]["label"])
                ax.set_xlabel("s" if x_axis == "time" else "sequence")
                ax.set_ylabel(unit)
                ax.set_title(titles[language == "zh"])
                if ax.lines:
                    ax.legend()
            fig.tight_layout()
            files.extend(_save(fig, output / language / "comparison"))
        finally:
            plt.close(fig)
    output.mkdir(parents=True, exist_ok=True)
    report = dict(x_axis=x_axis, runs=[dict(summary=summarize(run),
        directory=str(run["directory"]), csv_sha256=hashlib.sha256(
            (run["directory"] / "samples.csv").read_bytes()).hexdigest()) for run in runs],
        files=[str(path.relative_to(output)) for path in files])
    (output / "comparison.json").write_text(json.dumps(clean(report), ensure_ascii=False, indent=2,
                                                       allow_nan=False), encoding="utf-8")
    return files


def live_view(path, language="zh"):
    import matplotlib.pyplot as plt
    configure_style(language)
    fig = plt.figure(figsize=(14, 8))
    base_panels = ("error", "error_uv", "correction", "quality", "timing", "tcp_xy")
    panels = ()
    last_sequence = None
    while plt.fignum_exists(fig.number):
        run = load_run(path)
        sequence = len(run["rows"])
        if sequence != last_sequence:
            selected = base_panels + (("angle", "yaw", "stable_frames", "jacobian", "holes") if has_six_point_data(run) else ())
            if panels != selected:
                panels = selected
                fig.clear()
                axes = fig.subplots(math.ceil(len(panels)/3), 3, squeeze=False)
                for ax in list(axes.flat)[len(panels):]:
                    ax.set_visible(False)
            for ax, panel in zip(axes.flat, panels):
                ax.clear()
                draw_panel(ax, run, panel, language)
            fig.suptitle(f"{run['metadata']['label']} | {run['metadata']['source']} | {run['metadata']['outcome']}")
            fig.tight_layout(rect=(0, 0, 1, .96))
            fig.canvas.draw_idle()
            last_sequence = sequence
        plt.pause(.5)
        if run["metadata"]["outcome"] != "running":
            break
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--language", choices=("en", "zh"), default="zh")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--x-axis", choices=("time", "step"), default="time")
    parser.add_argument("--compare", nargs="+", type=Path)
    args = parser.parse_args(argv)
    import matplotlib
    matplotlib.use("TkAgg" if args.live else "Agg")
    if args.live:
        live_view(args.run, args.language)
    elif args.compare:
        export_comparison([load_run(args.run), *map(load_run, args.compare)],
                          args.output or args.run / "comparison", args.x_axis)
    else:
        export_run(load_run(args.run), args.output, args.x_axis)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
