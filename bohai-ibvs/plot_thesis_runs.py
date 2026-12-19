"""Make thesis figures from a versioned data snapshot, with no hardware imports."""

import argparse
from collections import Counter, defaultdict
import json
import csv
from pathlib import Path
import platform
import shutil
import textwrap

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt, ticker
import numpy as np

from thesis_experiment_data import (SNAPSHOT_VERSION, cohort_summary, cohorts, continuous_summary,
                                    dump_json, file_identity, freeze_runs, paired_comparisons)


FORMATS = ("png", "pdf", "svg")
PHASE_LABELS = {"photo_coarse": "High view", "servo_align": "Low view / box", "circle_fine": "Outer-rim fine"}


def axes(title, x=None, y=None, *, size=(8.5, 4.8)):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ax.set(title=title, xlabel=x or "", ylabel=y or "")
    ax.grid(axis="y", alpha=.22)
    return fig, ax


def group_label(key):
    return " / ".join(value for value in key if value not in ("unspecified", "resolution unspecified"))


def ecdf(ax, series):
    for label, data in series.items():
        values = sorted(value for value in data if value is not None and np.isfinite(value))
        if not values:
            continue
        n = len(values)
        ax.step([values[0], *values], np.arange(n + 1) / n, where="post", label=f"{label} (n={n})")
    if not ax.lines:
        return False
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.04)
    return True


def duration_stats(values):
    return continuous_summary(values)


def cohort_figures(snapshot, save):
    runs = snapshot["runs"]
    summary = cohort_summary(runs)
    for name, title in (("program_completion", "Program completion per task"),
                        ("independent_quality", "Independent inspection pass per inspected task"),
                        ("first_pass", "First-pass acceptance per inspected task")):
        groups = [item for item in summary if item[name]["n"]]
        if not groups:
            continue
        fig, ax = axes(title, "Proportion", size=(9, max(3.2, 1.7 + .53 * len(groups))))
        for index, item in enumerate(groups):
            stat = item[name]
            proportion = stat["successes"] / stat["n"]
            ax.barh(index, proportion, color="#317A8C", height=.58)
            if stat["wilson_95"] is not None:
                lo, hi = stat["wilson_95"]
                ax.hlines(index, lo, hi, color="#222", linewidth=2)
                ax.plot([lo, hi], [index, index], "|", color="#222")
            ax.text(.03, index, f"{stat['successes']}/{stat['n']}", va="center",
                    bbox={"facecolor": "white", "linewidth": 0, "alpha": .9})
        ax.set(yticks=range(len(groups)), yticklabels=[group_label(item["group"]) for item in groups], xlim=(0, 1.02))
        ax.set_ylim(-.7, len(groups) - .3)
        ax.xaxis.set_major_formatter(ticker.PercentFormatter(1.0))
        save(fig, name)

    phase_names = sorted({row["phase"] for run in runs for row in run["phase_intervals"]})
    phase_groups, stage_rows = [], []
    for key, group in cohorts(runs):
        samples = []
        for run in group:
            durations = defaultdict(float)
            for row in run["phase_intervals"]:
                durations[row["phase"]] += row["duration_s"]
            if durations:
                samples.append(durations)
        if samples:
            means = {phase: float(np.mean([sample.get(phase, 0.) for sample in samples])) for phase in phase_names}
            phase_groups.append((group_label(key), means))
            stage_rows.append({"group": key, "n_with_phase_data": len(samples), "mean_seconds": means})
    if any(any(times.values()) for _, times in phase_groups):
        fig, ax = axes("Mean logged stage time per task (including failed tasks)", "Seconds",
                       size=(10, max(4.5, 3 + .5 * len(phase_groups))))
        left = np.zeros(len(phase_groups))
        for index, phase in enumerate(phase_names):
            widths = np.array([times[phase] for _, times in phase_groups])
            if widths.any():
                ax.barh(range(len(phase_groups)), widths, left=left, label=phase,
                        color=plt.get_cmap("tab20")(index % 20))
                left += widths
        ax.set_yticks(range(len(phase_groups)), [label for label, _ in phase_groups])
        ax.set_ylim(-.7, len(phase_groups) - .3)
        if ax.containers:
            fig.legend(*ax.get_legend_handles_labels(), fontsize=8, ncols=3, loc="outside lower center")
        save(fig, "stage_time")

    failures = Counter((run["source"], run["failure_event"], run["failure_stage"]) for run in runs if run["failure_event"])
    if failures:
        fig, ax = axes("Last recorded failure by task", "Failed tasks", size=(9, max(3.6, 2.4 + .33 * len(failures))))
        ranked = failures.most_common()[::-1]
        ax.barh(range(len(ranked)), [count for _, count in ranked], color="#B55847")
        ax.set_yticks(range(len(ranked)), [" / ".join(str(part) for part in key) for key, _ in ranked])
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        save(fig, "failure_counts")
        ranked = failures.most_common()
        counts = np.array([count for _, count in ranked])
        fig, ax = axes("Task failure Pareto", "Failure event / stage", "Failed tasks", size=(10, 5.8))
        ax.bar(range(len(ranked)), counts, color="#B55847")
        ax.set_xticks(range(len(ranked)), [" / ".join(str(part) for part in key) for key, _ in ranked],
                      rotation=25, ha="right", fontsize=8)
        cumulative = ax.twinx()
        cumulative.plot(range(len(ranked)), 100 * np.cumsum(counts) / sum(counts), "o-", color="#317A8C")
        cumulative.set(ylabel="Cumulative percent", ylim=(0, 105))
        save(fig, "failure_pareto")

    tracked = [item for item in summary if item["tracking_frame_status"]]
    if tracked:
        fig, ax = axes("Tracking observations by logged status", "Fraction of recorded tracking frames",
                       size=(9, max(3.5, 2 + .52 * len(tracked))))
        statuses = sorted({status for item in tracked for status in item["tracking_frame_status"]})
        totals = [sum(item["tracking_frame_status"].values()) for item in tracked]
        left = np.zeros(len(tracked))
        for index, status in enumerate(statuses):
            fractions = np.array([item["tracking_frame_status"].get(status, 0) / total
                                  for item, total in zip(tracked, totals)])
            ax.barh(range(len(tracked)), fractions, left=left, label=status, height=.60,
                    color=plt.get_cmap("tab20")(index % 20))
            left += fractions
        ax.set_yticks(range(len(tracked)), [f"{group_label(item['group'])} ({total} frames)"
                                          for item, total in zip(tracked, totals)])
        ax.set(xlim=(0, 1), ylim=(-.7, len(tracked) - .3))
        ax.xaxis.set_major_formatter(ticker.PercentFormatter(1.0))
        fig.legend(*ax.get_legend_handles_labels(), fontsize=8, ncols=3, loc="outside lower center")
        save(fig, "tracking_status")

    for metric, label, unit in (("xy_error_mm", "Independent planar error", "mm"),
                                ("physical_error_mm", "Independent physical error", "mm"),
                                ("angle_error_deg", "Independent angle error", "deg")):
        for unit_name, at_hole in (("task", False), ("hole", True)):
            series = {group_label(key): [row.get(metric) for run in group for row in run["inspection"]
                                         if (row["hole_index"] is not None) == at_hole]
                      for key, group in cohorts(runs)}
            fig, ax = axes(f"{label} by {unit_name}", f"Error ({unit})", "Empirical cumulative fraction")
            if ecdf(ax, series):
                save(fig, f"{metric}_{unit_name}_ecdf")
            else:
                plt.close(fig)

    task_times, completed_times = {}, {}
    for key, members in cohorts(runs):
        label = group_label(key)
        task_times[label] = [run["elapsed_s"] for run in members]
        completed_times[label] = [run["elapsed_s"] for run in members if run["outcome"] == "reported_success"]
    for name, title, series in (("task_duration_all", "Elapsed time of all timed tasks", task_times),
                                ("task_duration_completed", "Elapsed time of completed tasks", completed_times)):
        fig, ax = axes(title, "Seconds", "Empirical cumulative fraction")
        if ecdf(ax, series):
            save(fig, name)
        else:
            plt.close(fig)

    if runs:
        fig, ax = axes("Task time in recorded start order", "Task within group", "Elapsed time (s)")
        for key, members in cohorts(runs):
            ordered = sorted(members, key=lambda run: run["run_id"])
            for success, marker in ((True, "o"), (False, "x")):
                points = [(index, run) for index, run in enumerate(ordered, 1)
                          if run["elapsed_s"] is not None and (run["outcome"] == "reported_success") == success]
                if points:
                    ax.scatter([index for index, _ in points], [run["elapsed_s"] for _, run in points],
                               marker=marker, label=group_label(key) + (" / complete" if success else " / incomplete"))
            timed_out = [(index, run) for index, run in enumerate(ordered, 1)
                         if run.get("timed_out") and run["elapsed_s"] is not None]
            if timed_out:
                ax.scatter([index for index, _ in timed_out], [run["elapsed_s"] for _, run in timed_out],
                           marker="^", facecolors="none", edgecolors="#B55847", s=80, label="Timeout / stopped")
        if ax.collections:
            ax.legend(fontsize=6)
            save(fig, "task_time_scatter")
        else:
            plt.close(fig)

        ordered = sorted(runs, key=lambda run: run["run_id"])
        hole_count = max([int(run["config"].get("hole_count") or 0) for run in runs] + [0])
        result = np.full((len(ordered), hole_count + 1), np.nan)
        for index, run in enumerate(ordered):
            ended = run["outcome"] in {"reported_success", "failed", "error", "interrupted", "timeout"}
            if ended:
                result[index, 0] = float(run["outcome"] == "reported_success")
            for row in run["samples"]:
                hole = row["hole_index"]
                if hole is not None and 1 <= hole <= hole_count and row["event"] in {"hole_start", "hole_complete"}:
                    result[index, int(hole)] = 1. if row["event"] == "hole_complete" else 0. if ended else np.nan
        fig, ax = axes("Logged program outcomes by task and hole", "Task / hole", "Run ID",
                       size=(9, max(4, .23 * len(ordered) + 2)))
        colors = matplotlib.colors.ListedColormap(["#B55847", "#317A8C"])
        colors.set_bad("#D9DEE2")
        ax.imshow(result, aspect="auto", cmap=colors, vmin=0, vmax=1)
        ax.set_xticks(range(hole_count + 1), ["Task", *[f"H{i}" for i in range(1, hole_count + 1)]])
        ax.set_yticks(range(len(ordered)), [run["run_id"] for run in ordered], fontsize=6)
        ax.set_title("Program outcomes (blue completed, red incomplete, grey unavailable)")
        ax.grid(False)
        ax.set_xticks(np.arange(-.5, hole_count + 1, 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(ordered), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        save(fig, "task_hole_results")

    request_times = defaultdict(list)
    operation_times = defaultdict(list)
    residuals = defaultdict(list)
    reasons = Counter()
    for key, members in cohorts(runs):
        for run in members:
            for event in run["events"]:
                data = event["details"]
                if event["event"] == "vision_request":
                    http_status, business_code = data.get("http_status"), data.get("response_code")
                    failed = data.get("error_type") or http_status not in (None, 200) or business_code not in (None, 200)
                    request_times[(*key, data["route"], "error" if failed else "response")].append(
                        data["request_and_parse_ms"])
                if event["event"] == "xy_learning":
                    group = (*key, data.get("workpoint", "unspecified"))
                    reasons[(*group, data.get("reason", "unknown"))] += 1
                    if data.get("prediction_residual_px") is not None:
                        residuals[group].append(data["prediction_residual_px"])
                if event["event"] == "operation_end":
                    operation_times[(*key, data["operation"], event["phase"])].append(data["duration_ms"])
    for series, filename, title, unit in (
        (request_times, "request_latency", "Client request and parse time", "ms"),
        (residuals, "xy_prediction_residual", "XY prediction residual before update", "px"),
        (operation_times, "operation_time", "Recorded motion / arrival / settling intervals", "ms"),
    ):
        if series:
            fig, ax = axes(title, unit, "Empirical cumulative fraction")
            if ecdf(ax, {group_label(key): values for key, values in sorted(series.items())}):
                save(fig, filename)
            else:
                plt.close(fig)
    return {"cohorts": summary, "stage_time": stage_rows,
            "task_duration_seconds": {label: {"all": duration_stats(values),
                                             "completed": duration_stats(completed_times[label])}
                                      for label, values in task_times.items()},
            "request_latency_ms": [{"group": key, **duration_stats(values)} for key, values in sorted(request_times.items())],
            "xy_prediction_residual_px": [{"group": key, **duration_stats(values)} for key, values in sorted(residuals.items())],
            "operation_time_ms": [{"group": key, **duration_stats(values)} for key, values in sorted(operation_times.items())],
            "xy_update_reasons": [{"group": key, "count": count} for key, count in sorted(reasons.items())]}


def image_figures(trials, save):
    summary = []
    groups = defaultdict(list)
    for row in trials:
        groups[(row.get("source") or "unspecified", row["workpiece_type"],
                row["condition_id"], row["method_id"])].append(row)
    for key, rows in sorted(groups.items()):
        summary.append({"group": key, "images": len(rows), "scenes": len({row["scene_id"] for row in rows}),
                        "valid_images": sum(row["valid"] for row in rows),
                        "error_px": duration_stats(row["error_px"] for row in rows if row["valid"]),
                        "error_mm": duration_stats(row["error_mm"] for row in rows if row["valid"]),
                        "latency_ms": duration_stats(row["latency_ms"] for row in rows),
                        "timing_components_ms": {field[5:-3]: duration_stats(row.get(field) for row in rows)
                                                 for field in sorted({field for row in rows for field in row
                                                                      if field.startswith("time_") and field.endswith("_ms")})}})
    for unit in ("px", "mm"):
        series = {group_label(key): [row[f"error_{unit}"] for row in rows if row["valid"]]
                  for key, rows in sorted(groups.items())}
        fig, ax = axes("Image evaluation: independent reference", f"Error ({unit})", "Empirical cumulative fraction")
        if ecdf(ax, series):
            save(fig, f"image_error_{unit}_ecdf")
        else:
            plt.close(fig)
        plotted = [row for row in summary if row[f"error_{unit}"]["n"] and row["latency_ms"]["n"]]
        if plotted:
            fig, ax = axes("Image evaluation: error and latency", "Median latency (ms), all timed images",
                           f"Median error ({unit}), valid estimates")
            for row in plotted:
                ax.scatter(row["latency_ms"]["median"], row[f"error_{unit}"]["median"],
                           label=f"{group_label(row['group'])} ({row['valid_images']}/{row['images']} valid)")
            ax.legend(fontsize=8)
            save(fig, f"image_error_latency_{unit}")
    components = sorted({field for row in summary for field in row["timing_components_ms"]})
    if components:
        fig, ax = axes("Measured timing components in image evaluation", "Median time (ms)", size=(9, max(4, len(components)*.45 + 2)))
        for row in summary:
            measured = [(index, row["timing_components_ms"].get(field, {}).get("median"))
                        for index, field in enumerate(components)]
            measured = [(index, value) for index, value in measured if value is not None]
            if measured:
                positions, values = zip(*measured)
                ax.scatter(values, positions, label=group_label(row["group"]))
        ax.set_yticks(range(len(components)), components)
        if ax.collections:
            ax.legend(fontsize=8)
            save(fig, "image_timing_components")
        else:
            plt.close(fig)
    return summary


def detail_figures(run, save, x_axis="time"):
    title = f"{run['label']} | {run['source']} | {run['outcome']}"
    rows = run["samples"]
    phases = list(dict.fromkeys(row["phase"] for row in rows if row["event"] in ("vision", "detection_failed")))
    if phases:
        fig, panels = plt.subplots(len(phases), 1, figsize=(9, 2.9 * len(phases)), layout="constrained", squeeze=False)
        fig.suptitle(title)
        config = run["config"]
        thresholds = {"photo_coarse": config.get("photo_coarse", {}).get("tolerance_px"),
                      "servo_align": config.get("align_tol_px"), "circle_fine": config.get("fine_align_tol_px")}
        for ax, phase in zip(panels.flat, phases):
            selected = [row for row in rows if row["phase"] == phase and row["event"] in ("vision", "detection_failed")]
            failure_in_legend = False
            # Disconnect different holes and preserve gaps from rejected observations.
            for index, hole in enumerate(dict.fromkeys(row["hole_index"] for row in selected)):
                observations = [row for row in selected if row["hole_index"] == hole]
                field = "elapsed_s" if x_axis == "time" else "stage_iteration"
                coordinates = [row.get(field) if row.get(field) is not None else row["iteration"] for row in observations]
                failed = [value for value, row in zip(coordinates, observations) if row["event"] == "detection_failed"]
                for field, label in (("error_u_px", "u"), ("error_v_px", "v"), ("error_norm_px", "norm")):
                    ax.plot(coordinates,
                            [np.nan if row[field] is None else row[field] for row in observations],
                            ".-", color={"u": "#2F6994", "v": "#C57429", "norm": "#282E38"}[label],
                            label=label if index == 0 else "_nolegend_")
                if failed:
                    ax.plot(failed, [.06] * len(failed), "x", color="#B94039", transform=ax.get_xaxis_transform(),
                            label="Unavailable" if not failure_in_legend else "_nolegend_")
                    failure_in_legend = True
            if thresholds.get(phase) is not None:
                ax.axhline(thresholds[phase], color="#909398", linestyle="--", label="Threshold (norm)")
            ax.set(title=PHASE_LABELS.get(phase, phase),
                   xlabel="Elapsed seconds" if x_axis == "time" else "Stage observation", ylabel="Image error (px)")
            if ax.get_xlim()[0] < 0:
                ax.set_xlim(left=0)
            ax.legend(ncol=3, fontsize=8)
            ax.grid(alpha=.2)
        save(fig, "convergence")

    tracking = [row for row in rows if row["event"] == "tracking_frame"]
    if tracking:
        fig, ax = axes(title + " — locked target", "Elapsed seconds", "Logical hole ID (0 = no lock)")
        for usable, marker, color, label in ((True, "o", "#397B8A", "Locked / tracked"),
                                               (False, "x", "#BA5445", "Unavailable / rejected")):
            selected = [row for row in tracking if (row["tracking_status"] in ("locked", "tracked")) == usable]
            if selected:
                ax.scatter([row["elapsed_s"] for row in selected], [row["target_hole_id"] or 0 for row in selected],
                           marker=marker, c=color, s=18, label=label)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        ax.legend(fontsize=8)
        save(fig, "identity_timeline")

    plot_learning(run["events"], title, save)

    fine = [event for log in run.get("circle_events", []) for event in log["events"]
            if event["event"] == "fine_measurement"]
    if fine:
        fig, panels = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
        fig.suptitle(title + " — fitted centre quality")
        for index, event in enumerate(fine, 1):
            quality = event.get("quality", {})
            for field, ax in (("rmse_px", panels[0]), ("angular_coverage", panels[1])):
                if quality.get(field) is not None:
                    ax.plot(index, quality[field], ".", color="#317A8C")
        panels[0].set(ylabel="Radial RMSE (px)")
        panels[1].set(xlabel="Fine measurement", ylabel="Angular coverage")
        save(fig, "circle_quality")


def write_registry(snapshot, path):
    fields = ("run_id", "experiment_id", "method_id", "workpiece_type", "specimen_id", "placement_id",
              "paired_initial_id", "block_id", "trial_role", "learning_state", "condition_id", "client_commit",
              "service_commit", "model_hash", "calibration_id", "session_id", "initial_error_px", "focus",
              "outcome", "retry_count", "manual_intervention", "physical_error_mm", "xy_error_mm",
              "inspection_method", "measurement_uncertainty_mm", "screw_quality", "total_time_s", "fail_stage")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for run in snapshot["runs"]:
            inspection = next((row for row in run["inspection"] if row["hole_index"] is None), {})
            row = {field: run["experiment"].get(field) for field in fields}
            row.update({field: inspection[field] for field in fields if field in inspection})
            row.update(run_id=run["run_id"], method_id=run["group"][2], workpiece_type=run["group"][1],
                       outcome=run["outcome"], total_time_s=run["elapsed_s"], fail_stage=run["failure_stage"],
                       client_commit=run["experiment"].get("client_revision", {}).get("commit"),
                       session_id=next((item["tracking_session_id"] for item in run["samples"]
                                        if item["event"] == "tracking_frame"), None),
                       initial_error_px=next((item["error_norm_px"] for item in run["samples"]
                                              if item["event"] == "vision"), None))
            focus = {event["details"]["workpoint"]: event["details"]["focus"] for event in run["events"]
                     if event["event"] in {"focus_learned", "xy_stage_start"} and "focus" in event["details"]}
            if focus:
                row["focus"] = focus
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def paired_figures(comparisons, save):
    for index, comparison in enumerate(comparisons, 1):
        points = comparison["pairs"]
        metric = {"completed_time_s": "Completed task time (s)", "xy_error_mm": "Planar error (mm)",
                  "physical_error_mm": "Physical error (mm)", "angle_error_deg": "Angle error (deg)"}[comparison["metric"]]
        fig, ax = axes("", "Method", metric)
        fig.suptitle(textwrap.fill(group_label(comparison["group"]), 95), fontsize=9)
        for row in points:
            ax.plot([0, 1], [row["value_a"], row["value_b"]], "o-", color="#317A8C", alpha=.55, markersize=4)
        ax.set_xticks([0, 1], [comparison["method_a"], comparison["method_b"]])
        interval = comparison["median_difference_95"]
        interval_label = f"[{interval[0]:.4g}, {interval[1]:.4g}]" if interval is not None else "unavailable"
        ax.set_title(f"{len(points)} paired tasks | Median B-A = {comparison['difference']['median']:.4g}\n"
                     f"95% block bootstrap CI = {interval_label}")
        save(fig, f"paired_{index:03d}_{comparison['metric']}")


def plot_learning(events, title, save):
    focus = [event for event in events if event["event"] in ("focus_learned", "focus_reference_required")]
    if focus:
        fig, ax = axes(title + " — focus observations", "Focus setting", "Hole-edge sharpness")
        for event in focus:
            data = event["details"]
            scores = sorted((int(key), value) for key, value in data.get("scores", {}).items())
            if scores:
                ax.plot(*zip(*scores), ".-", label=f"{data['workpoint']} / hole {event.get('hole_index', 0)}")
        if ax.lines:
            ax.legend(fontsize=8)
            save(fig, "focus_scores")
        else:
            plt.close(fig)

    xy = [event for event in events if event["event"] == "xy_learning" and "J" in event["details"]]
    if xy:
        fig, panels = plt.subplots(2, 1, figsize=(8.5, 6), layout="constrained")
        fig.suptitle(title + " — XY estimation")
        groups = defaultdict(list)
        for index, event in enumerate(xy, 1):
            groups[event["details"].get("workpoint", "unspecified")].append((index, event["details"]))
        for stage, points in groups.items():
            x = [index for index, _ in points]
            for i, j in np.ndindex(2, 2):
                panels[0].plot(x, [row["J"][i][j] for _, row in points], ".", label=f"{stage} J{i+1}{j+1}")
            panels[1].plot(x, [row.get("condition", np.nan) for _, row in points], ".", label=stage)
        panels[0].set(ylabel="Jacobian (px/mm)")
        panels[1].set(xlabel="Recorded update attempt", ylabel="Condition number")
        for ax in panels:
            ax.legend(ncol=4, fontsize=8)
        save(fig, "xy_jacobian")

    level = [event for event in events if event["event"] in ("level_observation", "level_measured") and
             event["details"].get("feature") is not None]
    if level:
        fig, ax = axes(title + " — observed tilt", "Observation", "Estimated angle (deg)")
        features = np.rad2deg(np.asarray([event["details"]["feature"] for event in level], dtype=float))
        for i, label in enumerate(("axis 1", "axis 2")):
            ax.plot(np.arange(1, len(level)+1), features[:, i], ".-", label=label)
        ax.plot(np.arange(1, len(level)+1), np.linalg.norm(features, axis=1), ".-", label="norm")
        ax.legend()
        save(fig, "level_tilt")


def render(snapshot, output):
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Choose an empty output directory: {output}")
    available = {run["run_id"] for run in snapshot["runs"]}
    requested = snapshot.get("detail_runs", [])
    if set(requested) - available:
        raise ValueError("Each --detail-run must match a run_id in the report")
    output.mkdir(parents=True, exist_ok=True)
    data_file = output / "plot_data.json"
    dump_json(data_file, snapshot)
    files = []

    def save(fig, name):
        try:
            for suffix in FORMATS:
                path = output / f"{name}.{suffix}"
                path.parent.mkdir(parents=True, exist_ok=True)
                metadata = {"png": {}, "pdf": {"CreationDate": None, "ModDate": None}, "svg": {"Date": None}}
                fig.savefig(path, dpi=200, metadata=metadata[suffix])
                files.append(path.relative_to(output).as_posix())
        finally:
            plt.close(fig)

    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    cjk_font = next((name for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC")
                     if name in available_fonts), None)
    font_families = ["DejaVu Sans", cjk_font] if cjk_font else ["DejaVu Sans"]
    with plt.rc_context({"font.family": font_families, "svg.fonttype": "none", "svg.hashsalt": "ibvs-thesis-v1",
                         "pdf.fonttype": 42}):
        summary = cohort_figures(snapshot, save)
        summary["image_trials"] = image_figures(snapshot["image_trials"], save)
        options = snapshot.get("statistics_options", {})
        summary["paired_comparisons"] = paired_comparisons(
            snapshot["runs"], seed=options.get("bootstrap_seed", 0), resamples=options.get("bootstrap_resamples", 2000))
        paired_figures(summary["paired_comparisons"], save)
        for index, run in enumerate(snapshot["runs"], 1):
            if run["run_id"] in requested:
                detail_figures(run, lambda fig, name: save(fig, f"run_{index:03d}/{name}"),
                               snapshot.get("x_axis", "time"))
    dump_json(output / "statistics.json", summary)
    write_registry(snapshot, output / "trial_registry.csv")
    font_files = [Path(font_manager.findfont(font_manager.FontProperties(family=name))) for name in font_families]
    source = Path(__file__).resolve()
    code = output / "code"
    code.mkdir()
    for name in ("plot_thesis_runs.py", "thesis_experiment_data.py", "plot_servo_run.py", "plot_panels.py",
                 "plot_tracking.py", "servo_telemetry.py", "run_logging.py", "experiment_recording.py"):
        shutil.copyfile(source.parent / name, code / name)
    (code / "requirements.txt").write_text(
        f"numpy=={np.__version__}\nmatplotlib=={matplotlib.__version__}\n", encoding="utf-8")
    dump_json(output / "manifest.json", {"schema_version": SNAPSHOT_VERSION, "snapshot": file_identity(data_file, output),
                                         "renderer": [file_identity(p, source.parent) for p in
                                                      (source, source.with_name("thesis_experiment_data.py"))],
                                         "python": platform.python_version(), "matplotlib": matplotlib.__version__,
                                         "numpy": np.__version__, "fonts": font_families, "files": files,
                                         "font_files": [file_identity(path, path.parent) for path in font_files],
                                         "reproduction_code": [file_identity(path, output) for path in sorted(code.iterdir())],
                                         "data_files": [file_identity(output / name, output) for name in
                                                        ("statistics.json", "trial_registry.csv")]})
    return len(files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path, help="Paths to RunTelemetry directories")
    parser.add_argument("--replay", type=Path, help="Redraw directly from a previous plot_data.json")
    parser.add_argument("--inspection", type=Path, help="Independent task/hole inspection CSV")
    parser.add_argument("--image-trials", type=Path, help="Independent image evaluation CSV")
    parser.add_argument("--detail-run", action="append", default=[], help="Run ID for diagnostics; repeat as needed")
    parser.add_argument("--trial-role", action="append", choices=("pilot", "calibration", "tuning", "test", "unspecified"),
                        help="Select registered trial roles; repeat to include multiple roles")
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--x-axis", choices=("time", "iteration"), default="time")
    parser.add_argument("--output", type=Path, required=True, help="Empty directory for snapshot, statistics and figures")
    args = parser.parse_args(argv)
    if args.bootstrap_seed < 0 or args.bootstrap_resamples < 100:
        parser.error("bootstrap seed must be nonnegative and resamples must be at least 100")
    try:
        if args.replay:
            if args.runs or args.inspection or args.image_trials or args.detail_run or args.trial_role:
                parser.error("--replay uses the stored input and plot selection")
            snapshot = json.loads(args.replay.read_text(encoding="utf-8"))
            if snapshot.get("schema_version") != SNAPSHOT_VERSION:
                raise ValueError("Unsupported plot_data schema_version")
        else:
            if not (args.runs or args.image_trials):
                parser.error("Provide at least one run, --image-trials or --replay")
            snapshot = freeze_runs(args.runs, args.inspection, args.image_trials)
            if args.trial_role:
                snapshot["runs"] = [run for run in snapshot["runs"]
                                    if run["experiment"].get("trial_role", "unspecified") in args.trial_role]
                if not snapshot["runs"] and not snapshot["image_trials"]:
                    raise ValueError("No runs match the requested trial role")
            snapshot["selection"] = {"trial_roles": args.trial_role}
            snapshot["x_axis"] = args.x_axis
            snapshot["statistics_options"] = dict(bootstrap_seed=args.bootstrap_seed,
                                                  bootstrap_resamples=args.bootstrap_resamples)
            snapshot["detail_runs"] = args.detail_run or ([snapshot["runs"][0]["run_id"]] if len(snapshot["runs"]) == 1 else [])
        count = render(snapshot, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"{count} figure files saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
