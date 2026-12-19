"""自动调平运行数据可视化。

用法：
    python tools/plot_auto_level.py runs/<run_dir>
    python tools/plot_auto_level.py runs/<run1> runs/<run2> runs/<run3> --output runs/level_compare

读取 RunTelemetry 的 events.jsonl（优先）或 report.json/session.json 的 events，
输出倾角收敛、控制迭代、实际旋转、雅可比热力图和孔位叠加图。
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

import numpy as np

PANELS = ("tilt", "control", "motion", "jacobian")


def _load_events(path: Path) -> list[dict]:
    path = path.resolve()
    if path.is_file():
        if path.suffix == ".jsonl":
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            return rows
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data.get("events", []) if isinstance(data, dict) else []
    if (path / "events.jsonl").is_file():
        return _load_events(path / "events.jsonl")
    for name in ("report.json", "session.json"):
        if (path / name).is_file():
            return _load_events(path / name)
    raise FileNotFoundError(f"{path} 下没有 events.jsonl/report.json/session.json")


def _level_events(events: list[dict], stage="pick") -> list[dict]:
    chosen = []
    for event in events:
        if not isinstance(event, dict):
            continue
        name = str(event.get("event", ""))
        if stage == "place" and name.startswith("base_level_"):
            name = "level_" + name[len("base_level_"):]
            chosen.append(dict(event, event="level_pick_ready" if name == "level_ready" else name))
        elif name.startswith("level_") and event.get("level_stage", "pick") == stage:
            chosen.append(dict(event))
    if not chosen:
        raise ValueError("没有找到 level_* 事件；请确认运行数据来自自动调平")
    start = chosen[0].get("time", 0.0)
    for index, event in enumerate(chosen):
        if "elapsed_s" not in event:
            event["elapsed_s"] = float(event.get("time", start)) - float(start)
        event["_order"] = index
    return chosen


def _tilt_series(events: list[dict]) -> list[dict]:
    series = []
    for event in events:
        if event.get("event") != "level_observation":
            continue
        metadata = event.get("metadata") or {}
        feature = np.asarray(event.get("feature") or [], dtype=float).reshape(-1)
        tilt = metadata.get("tilt_deg")
        series.append(dict(
            order=event["_order"], index=len(series), elapsed_s=event.get("elapsed_s", 0.0),
            tilt_deg=float(tilt) if tilt is not None else float("nan"),
            feature_norm=float(np.linalg.norm(feature)) if feature.size else float("nan"),
            reprojection=metadata.get("reprojection_rms_px"),
            tcp=event.get("tcp"),
        ))
    return series


def _control_series(events: list[dict]) -> list[dict]:
    series = []
    for event in events:
        if event.get("event") != "level_control":
            continue
        delta = np.asarray(event.get("delta_deg") or [], dtype=float).reshape(-1)
        singular = np.asarray(event.get("singular_values") or [], dtype=float).reshape(-1)
        series.append(dict(
            iteration=int(event.get("iteration", len(series))),
            error_norm=float(event.get("error_norm", float("nan"))),
            step_norm=float(np.linalg.norm(delta)) if delta.size else float("nan"),
            delta=delta.tolist(), singular=singular.tolist(),
            elapsed_s=event.get("elapsed_s", 0.0),
        ))
    return series


def _motion_series(events: list[dict]) -> list[dict]:
    series, pending = [], None
    for event in events:
        name = event.get("event")
        if name == "level_motion_requested":
            pending = event
        elif name == "level_motion_reached" and pending is not None:
            requested = np.asarray(pending.get("delta_deg") or [], dtype=float).reshape(-1)
            actual = np.asarray(event.get("actual_delta_deg") or [], dtype=float).reshape(-1)
            series.append(dict(
                requested_norm=float(np.linalg.norm(requested)) if requested.size else float("nan"),
                actual_norm=float(np.linalg.norm(actual)) if actual.size else float("nan"),
                target_tcp=pending.get("target_tcp"), actual_tcp=event.get("actual_tcp"),
                elapsed_s=event.get("elapsed_s", 0.0),
            ))
            pending = None
    return series


def _matrix_events(events: list[dict]) -> dict:
    calibration = next((e for e in events if e.get("event") == "level_rotation_calibration"), None)
    xy = next((e for e in events if e.get("event") == "level_xy_calibrated"), None)
    levelled = next((e for e in events if e.get("event") == "level_levelled"), None)
    ready = next((e for e in events if e.get("event") == "level_pick_ready"), None)
    return dict(calibration=calibration, xy=xy, levelled=levelled, ready=ready)


def _overlays(events: list[dict], output: Path) -> list[Path]:
    """每个 level_observation 取它之前最后一张 level_frame，叠加孔心。"""
    import cv2
    frames = [e for e in events if e.get("event") == "level_frame" and e.get("image")]
    if not frames:
        return []
    observations = [e for e in events if e.get("event") == "level_observation"]
    chosen = []
    for observation in observations:
        before = [f for f in frames if f["_order"] < observation["_order"]]
        if before:
            chosen.append((observation, before[-1]))
    if not chosen:
        chosen = [(None, frames[-1])]
    target = output / "overlays"
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for index, (observation, frame_event) in enumerate(chosen):
        image_path = Path(frame_event["image"])
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        points = np.asarray(frame_event.get("points_uv") or [], dtype=float).reshape(-1, 2)
        diameters = np.asarray(frame_event.get("diameters") or [], dtype=float).reshape(-1)
        for number, (point, diameter) in enumerate(zip(points, diameters), 1):
            center = tuple(int(round(v)) for v in point)
            radius = max(2, int(round(diameter / 2.0)))
            cv2.circle(image, center, radius, (40, 220, 40), 3)
            cv2.putText(image, str(number), (center[0] + 6, center[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 220, 40), 2, cv2.LINE_AA)
        tilt = None if observation is None else (observation.get("metadata") or {}).get("tilt_deg")
        label = f"obs {index + 1}  frame {frame_event.get('frame_id')}"
        if tilt is not None:
            label += f"  tilt {float(tilt):.3f} deg"
        cv2.putText(image, label, (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3, cv2.LINE_AA)
        scale = 1920.0 / image.shape[1]
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        path = target / f"obs_{index + 1:02d}_frame_{frame_event.get('frame_id')}.jpg"
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        written.append(path)
    return written


def _style(language: str) -> None:
    import matplotlib as mpl
    fonts = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"] if language == "zh" else ["DejaVu Sans"]
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": fonts,
                         "axes.unicode_minus": False, "axes.grid": True, "grid.alpha": .22,
                         "font.size": 10, "savefig.dpi": 200})


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def _plot_tilt(tilt: list[dict], events: list[dict], output: Path, language: str) -> Path:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    index = [row["index"] + 1 for row in tilt]
    axes[0].plot(index, [row["tilt_deg"] for row in tilt], "o-", color="#1f77b4")
    tolerance = next((e for e in events if e.get("event") == "level_controller_start"), {}).get("tolerance")
    if tolerance:
        axes[0].axhline(math.degrees(float(tolerance[0])), color="#d62728", linestyle="--", label="单轴容差")
        axes[0].legend()
    axes[0].set_xlabel("观测序号" if language == "zh" else "observation")
    axes[0].set_ylabel("估计倾角 / deg" if language == "zh" else "tilt / deg")
    axes[0].set_title("倾角收敛" if language == "zh" else "Tilt convergence")
    axes[1].plot(index, [row["feature_norm"] for row in tilt], "o-", color="#ff7f0e")
    if tolerance:
        axes[1].axhline(1.0, color="#d62728", linestyle="--", label="归一化容差")
        axes[1].legend()
    axes[1].set_xlabel("观测序号" if language == "zh" else "observation")
    axes[1].set_ylabel("特征范数" if language == "zh" else "feature norm")
    axes[1].set_title("特征收敛" if language == "zh" else "Feature convergence")
    path = output / "01_tilt_convergence.png"
    _save(fig, path)
    return path


def _plot_control(control: list[dict], output: Path, language: str) -> Path:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if control:
        iterations = [row["iteration"] for row in control]
        axes[0].plot(iterations, [row["error_norm"] for row in control], "o-", color="#1f77b4", label="误差范数")
        axes[0].axhline(1.0, color="#d62728", linestyle="--", label="容差")
        axes[0].set_xlabel("迭代" if language == "zh" else "iteration")
        axes[0].set_ylabel("归一化误差" if language == "zh" else "normalized error")
        axes[0].set_title("控制误差" if language == "zh" else "Control error")
        axes[0].legend()
        axes[1].plot(iterations, [row["step_norm"] for row in control], "o-", color="#2ca02c", label="指令步长")
        for number in range(max((len(row["singular"]) for row in control), default=0)):
            values = [row["singular"][number] if number < len(row["singular"]) else float("nan") for row in control]
            axes[1].plot(iterations, values, "s--", label=f"奇异值 {number + 1}")
        axes[1].set_xlabel("迭代" if language == "zh" else "iteration")
        axes[1].set_ylabel("deg / 归一化" if language == "zh" else "deg / normalized")
        axes[1].set_title("步长与雅可比奇异值" if language == "zh" else "Step and Jacobian singular values")
        axes[1].legend()
    else:
        axes[0].text(0.5, 0.5, "无 level_control 事件", ha="center", va="center")
        axes[0].axis("off")
        axes[1].axis("off")
    path = output / "02_control_iterations.png"
    _save(fig, path)
    return path


def _plot_motion(motion: list[dict], output: Path, language: str) -> Path:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    if motion:
        index = list(range(1, len(motion) + 1))
        ax.plot(index, [row["requested_norm"] for row in motion], "o-", label="请求旋转")
        ax.plot(index, [row["actual_norm"] for row in motion], "s--", label="实际旋转")
        ax.set_xlabel("运动序号" if language == "zh" else "motion index")
        ax.set_ylabel("旋转量 / deg" if language == "zh" else "rotation / deg")
        ax.set_title("实际旋转与请求旋转" if language == "zh" else "Requested vs actual rotation")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "无 level_motion_* 事件", ha="center", va="center")
        ax.axis("off")
    path = output / "03_motion_actual.png"
    _save(fig, path)
    return path


def _plot_jacobians(matrices: dict, output: Path, language: str) -> Path:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key, title in ((axes[0], "calibration", "旋转雅可比 J"),
                           (axes[1], "xy", "XY 雅可比 J")):
        event = matrices.get(key)
        matrix = None
        if event:
            matrix = event.get("J") if key == "calibration" else event.get("jacobian")
        if matrix is None:
            ax.text(0.5, 0.5, "无数据", ha="center", va="center")
            ax.axis("off")
            continue
        array = np.asarray(matrix, dtype=float)
        image = ax.imshow(array, cmap="coolwarm")
        ax.set_title(title if language == "zh" else title.replace("雅可比", "Jacobian"))
        for row in range(array.shape[0]):
            for column in range(array.shape[1]):
                ax.text(column, row, f"{array[row, column]:.3f}", ha="center", va="center", fontsize=9)
        ax.set_xticks(range(array.shape[1]))
        ax.set_yticks(range(array.shape[0]))
        fig.colorbar(image, ax=ax, fraction=0.046)
    path = output / "04_jacobians.png"
    _save(fig, path)
    return path


def _summary(path: Path, tilt: list[dict], control: list[dict], matrices: dict, overlays: list[Path]) -> dict:
    ready = matrices.get("ready") or {}
    result = ready.get("result") or {}
    geometry = result.get("geometry") or {}
    return dict(
        path=str(path), observations=len(tilt), controls=len(control),
        initial_tilt_deg=tilt[0]["tilt_deg"] if tilt else None,
        final_tilt_deg=geometry.get("tilt_deg", tilt[-1]["tilt_deg"] if tilt else None),
        levelled_iterations=(matrices.get("levelled") or {}).get("iterations"),
        rotation_residual=(matrices.get("calibration") or {}).get("residual"),
        rotation_signal=(matrices.get("calibration") or {}).get("signal"),
        xy_jacobian=(matrices.get("xy") or {}).get("jacobian"),
        overlay_count=len(overlays),
    )


def _html_report(output: Path, summaries: list[dict], figures: list[Path], overlays: list[Path], language: str) -> Path:
    title = "自动调平数据报告" if language == "zh" else "Auto-level report"
    rows = "".join(
        f"<tr><td>{html.escape(Path(item['path']).name)}</td><td>{item['observations']}</td>"
        f"<td>{item['initial_tilt_deg'] if item['initial_tilt_deg'] is not None else ''}</td>"
        f"<td>{item['final_tilt_deg'] if item['final_tilt_deg'] is not None else ''}</td>"
        f"<td>{item['levelled_iterations']}</td><td>{item['rotation_residual']}</td>"
        f"<td>{item['rotation_signal']}</td><td>{html.escape(str(item['xy_jacobian']))}</td></tr>"
        for item in summaries)
    figures_html = "".join(
        f"<h2>{html.escape(path.stem)}</h2><img src='{html.escape(path.name)}' style='max-width:100%;'>"
        for path in figures)
    overlays_html = "".join(
        f"<a href='overlays/{html.escape(path.name)}'><img src='overlays/{html.escape(path.name)}' "
        f"style='width:30%;margin:4px;border:1px solid #ddd;'></a>" for path in overlays)
    content = f"""<!doctype html><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:Segoe UI,Microsoft YaHei,sans-serif;margin:28px;color:#222}}
table{{border-collapse:collapse;margin:12px 0}}td,th{{border:1px solid #ccc;padding:6px 10px;font-size:13px}}
th{{background:#f3f3f3}}h1{{font-size:24px}}h2{{font-size:16px;margin-top:22px}}
code{{background:#f6f6f6;padding:2px 4px}}</style>
<h1>{title}</h1><p>由 <code>tools/plot_auto_level.py</code> 生成。</p>
<table><tr><th>run</th><th>observations</th><th>initial tilt / deg</th><th>final tilt / deg</th>
<th>iterations</th><th>rotation residual</th><th>rotation signal</th><th>XY J</th></tr>{rows}</table>
{figures_html}
<h2>孔位叠加</h2>{overlays_html or '<p>本次数据没有 level_frame 原图。</p>'}
"""
    path = output / "report.html"
    path.write_text(content, encoding="utf-8")
    return path


def process(path: Path, output: Path, language: str, stage="pick") -> dict:
    events = _level_events(_load_events(path), stage)
    output.mkdir(parents=True, exist_ok=True)
    tilt = _tilt_series(events)
    control = _control_series(events)
    motion = _motion_series(events)
    matrices = _matrix_events(events)
    overlays = _overlays(events, output)
    figures = [
        _plot_tilt(tilt, events, output, language),
        _plot_control(control, output, language),
        _plot_motion(motion, output, language),
        _plot_jacobians(matrices, output, language),
    ]
    summary = _summary(path, tilt, control, matrices, overlays)
    summary["figures"] = [str(item) for item in figures]
    summary["overlays"] = [str(item) for item in overlays]
    return summary


def _run_tag(path: Path) -> str:
    metadata = path / "metadata.json" if path.is_dir() else None
    if metadata is not None and metadata.is_file():
        try:
            label = json.loads(metadata.read_text(encoding="utf-8")).get("label")
            if label:
                return str(label)
        except (OSError, ValueError):
            pass
    return path.name


def comparison(paths: list[Path], output: Path, language: str, stage="pick") -> Path:
    import matplotlib.pyplot as plt
    series = []
    for path in paths:
        events = _level_events(_load_events(path), stage)
        tilt = _tilt_series(events)
        matrices = _matrix_events(events)
        ready = matrices.get("ready") or {}
        final = (ready.get("result") or {}).get("geometry", {}).get("tilt_deg")
        if final is None:
            final = tilt[-1]["tilt_deg"] if tilt else float("nan")
        series.append((_run_tag(path), tilt, final))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for tag, tilt, _ in series:
        axes[0].plot([row["index"] + 1 for row in tilt], [row["tilt_deg"] for row in tilt],
                     "o-", label=tag)
    axes[0].set_xlabel("观测序号" if language == "zh" else "observation")
    axes[0].set_ylabel("倾角 / deg" if language == "zh" else "tilt / deg")
    axes[0].set_title("多次运行倾角收敛" if language == "zh" else "Tilt convergence")
    axes[0].legend(fontsize=8)
    positions = np.arange(len(series))
    width = 0.36
    initial = [tilt[0]["tilt_deg"] if tilt else float("nan") for _, tilt, _ in series]
    final = [value for _, _, value in series]
    axes[1].bar(positions - width / 2, initial, width, label="初始" if language == "zh" else "initial")
    axes[1].bar(positions + width / 2, final, width, label="最终" if language == "zh" else "final")
    axes[1].axhline(0.5, color="#d62728", linestyle="--", linewidth=1, label="单轴容差")
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels([tag for tag, _, _ in series], fontsize=8)
    axes[1].set_ylabel("倾角 / deg" if language == "zh" else "tilt / deg")
    axes[1].set_title("初末倾角对比" if language == "zh" else "Initial vs final tilt")
    axes[1].legend(fontsize=8)
    path = output / "comparison.png"
    _save(fig, path)
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="自动调平运行数据可视化")
    parser.add_argument("runs", nargs="+", type=Path, help="RunTelemetry 目录或 report.json/session.json")
    parser.add_argument("--output", type=Path, help="输出目录，默认第一个运行目录下的 level_figures")
    parser.add_argument("--language", choices=("zh", "en"), default="zh")
    parser.add_argument("--stage", choices=("pick", "place"), default="pick", help="取料或六点放置观察位")
    args = parser.parse_args(argv)
    output = args.output or (args.runs[0].resolve() if args.runs[0].is_dir() else args.runs[0].resolve().parent) / ("level_figures_" + args.stage)
    output.mkdir(parents=True, exist_ok=True)
    _style(args.language)
    summaries, figures, overlays = [], [], []
    for path in args.runs:
        summary = process(path, output / path.name, args.language, args.stage)
        summaries.append(summary)
        figures.extend(Path(item) for item in summary["figures"])
        overlays.extend(Path(item) for item in summary["overlays"])
    if len(args.runs) > 1:
        figures.append(comparison(args.runs, output, args.language, args.stage))
    report = _html_report(output, summaries, figures, overlays, args.language)
    print(json.dumps(dict(output=str(output), report=str(report), summaries=summaries), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
