"""Load experiment data without a camera, controller, or inference service."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from itertools import combinations
import numpy as np

from plot_servo_run import load_run


SNAPSHOT_VERSION = 1
FAILURE_EVENTS = {"detection_failed", "visual_failed", "motion_failed", "task_failed", "feedback_failed"}


def finite_json(value):
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def dump_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_identity(path, base):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": path.relative_to(base).as_posix(), "sha256": digest}


def read_events(path):
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    # A forcibly stopped writer can leave a partial final JSON line.
    if text and not text.endswith("\n"):
        head, _, last = text.rpartition("\n")
        try:
            json.loads(last)
        except json.JSONDecodeError:
            text = head
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def read_csv(path, required):
    if path is None:
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        rows = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{reader.line_num}: invalid CSV row")
            rows.append({key: value.strip() for key, value in row.items()})
    return rows


def boolean(value):
    if not value:
        return None
    choices = {"true": True, "1": True, "false": False, "0": False}
    if value.lower() not in choices:
        raise ValueError(f"Expected true, false, 1 or 0, got {value!r}")
    return choices[value.lower()]


def nonnegative(value):
    if not value:
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"Expected finite nonnegative measurement, got {value!r}")
    return number


def inspection_index(path):
    index = defaultdict(list)
    seen = set()
    for row in read_csv(path, ("run_id",)):
        hole = int(row["hole_index"]) if row.get("hole_index") else None
        key = (row["run_id"], hole)
        if not key[0] or key in seen or (hole is not None and hole < 1):
            raise ValueError(f"Invalid or duplicate inspection identity {key!r}")
        seen.add(key)
        row["hole_index"] = hole
        for name in ("quality_pass", "first_pass", "manual_intervention"):
            row[name] = boolean(row.get(name))
        for name in ("xy_error_mm", "physical_error_mm", "angle_error_deg", "measurement_uncertainty_mm", "retry_count"):
            row[name] = nonnegative(row.get(name))
        index[key[0]].append(row)
    return index


def image_trials(path):
    result, seen = [], set()
    for row in read_csv(path, ("image_id", "scene_id", "method_id", "workpiece_type", "condition_id", "valid")):
        key = (row["method_id"], row["image_id"])
        if any(not row[name] for name in ("image_id", "scene_id", "method_id", "workpiece_type", "condition_id")) or key in seen:
            raise ValueError(f"Invalid or duplicate image trial {key!r}")
        seen.add(key)
        row["valid"] = boolean(row["valid"])
        if row["valid"] is None:
            raise ValueError(f"Image trial {key!r} requires valid=true or false")
        for name in ("error_px", "error_mm", "latency_ms"):
            row[name] = nonnegative(row.get(name))
        for name in list(row):
            if name.startswith("time_") and name.endswith("_ms"):
                row[name] = nonnegative(row[name])
        result.append(row)
    return result


def phase_intervals(rows, elapsed):
    phases = [row for row in rows if row["event"] == "phase"]
    if not phases:
        return []
    intervals = []
    for index, row in enumerate(phases):
        end = phases[index + 1]["elapsed_s"] if index + 1 < len(phases) else elapsed
        if end is not None and end >= row["elapsed_s"]:
            intervals.append({"phase": row["phase"], "hole_index": row["hole_index"],
                              "start_s": row["elapsed_s"], "duration_s": end - row["elapsed_s"]})
    return intervals


def collect_run(path, inspections):
    run = load_run(path)
    directory = run.directory.resolve()
    meta, rows = run.metadata, finite_json(run.rows)
    run_id = meta.get("run_id") or directory.name
    source = meta.get("source", "unknown")
    config = meta.get("config", {})
    experiment = meta.get("experiment", {})
    camera_size = config.get("camera_size")
    resolution = "×".join(map(str, camera_size)) if isinstance(camera_size, (list, tuple)) else "resolution unspecified"
    elapsed = meta.get("elapsed_s")
    audit = directory / "telemetry.log"
    events = read_events(audit)
    files = [directory / "metadata.json", directory / "samples.csv"]
    if audit.exists():
        files.append(audit)
    if (directory / "artifacts.json").exists():
        files.append(directory / "artifacts.json")
    # Keep this value distinct from failures within runs that later recovered.
    failed_events = [row for row in rows if row["event"] in FAILURE_EVENTS]
    unsuccessful = meta.get("outcome") in {"failed", "interrupted", "error", "timeout"}
    last_failure = failed_events[-1] if unsuccessful and failed_events else {}
    last_phase = next((row["phase"] for row in reversed(rows) if row["event"] == "phase"), None)
    outcome = meta.get("outcome", "unknown")
    circle_logs = sorted(directory.glob("circle/*/events.jsonl"))
    files.extend(circle_logs)
    plot_events = []
    for event in events:
        if event["type"] in {"observation_learning", "experiment_event"}:
            if event["event"] == "vision_request":
                details = {key: value for key, value in event["details"].items() if key != "response"}
                event = {**event, "details": details}
            plot_events.append(event)
    return finite_json({
        "run_id": run_id, "label": run.label, "source": source, "config": config,
        "started_at": meta.get("started_at"),
        "experiment": experiment, "outcome": outcome, "elapsed_s": elapsed,
        "inspection": inspections.pop(run_id, []),
        "group": [source, experiment.get("workpiece_type") or config.get("workpiece_type") or "unspecified",
                  experiment.get("method_id") or run.label, experiment.get("condition_id") or "unspecified",
                  resolution, experiment.get("experiment_id") or "unspecified",
                  experiment.get("trial_role") or "unspecified", experiment.get("learning_state") or "unspecified"],
        "timed_out": outcome == "timeout" or "timeout" in str(meta.get("message", "")).lower()
                     or "超时" in str(last_failure.get("message") or meta.get("message", "")),
        "recording_integrity": {key: meta.get(key) for key in
                                ("recording_failed", "audit_log_failed", "run_log_mirror_failed")},
        "inputs": {"directory": str(directory), "files": [file_identity(file, directory) for file in files]},
        "phase_intervals": phase_intervals(rows, elapsed),
        "failure_stage": (last_failure.get("phase") or last_phase) if unsuccessful else None,
        "failure_event": (last_failure.get("event") or outcome) if unsuccessful else None,
        "failure_message": (last_failure.get("message") or meta.get("message")) if unsuccessful else None,
        "samples": rows, "circle_logs": [log.relative_to(directory).as_posix() for log in circle_logs],
        "circle_events": [{"log": log.relative_to(directory).as_posix(), "events": read_events(log)}
                          for log in circle_logs],
        "events": plot_events,
    })


def freeze_runs(paths, inspection=None, image_csv=None):
    checks = inspection_index(inspection)
    runs = [collect_run(path, checks) for path in paths]
    if len({run["run_id"] for run in runs}) != len(runs):
        raise ValueError("Duplicate run_id; pass each run only once")
    if checks:
        raise ValueError(f"Inspections have no matching run: {', '.join(sorted(checks))}")
    return {"schema_version": SNAPSHOT_VERSION, "runs": runs, "image_trials": image_trials(image_csv),
            "external_inputs": [file_identity(path.resolve(), path.resolve().parent)
                                for path in (inspection, image_csv) if path is not None]}


def wilson(successes, total):
    if not total:
        return None
    z = 1.959963984540054
    observed = successes / total
    scale = 1 + z * z / total
    center = (observed + z * z / (2 * total)) / scale
    half = z * math.sqrt((observed * (1 - observed) + z * z / (4 * total)) / total) / scale
    return [max(0., center - half), min(1., center + half)]


def cohorts(runs):
    groups = defaultdict(list)
    for run in runs:
        groups[tuple(run["group"])].append(run)
    for key, members in sorted(groups.items()):
        yield key, members


def cohort_summary(runs):
    result = []
    for key, members in cohorts(runs):
        completed = [run for run in members if run["outcome"] in {"reported_success", "failed", "interrupted", "error", "timeout"}]
        inspected = [(run, row) for run in members for row in run["inspection"]
                     if row["hole_index"] is None and row["quality_pass"] is not None]
        hole_checks = [row for run in members for row in run["inspection"]
                       if row["hole_index"] is not None and row["quality_pass"] is not None]
        first_pass = [(run, row) for run in members for row in run["inspection"]
                      if row["hole_index"] is None and row["first_pass"] is not None]

        def tally(total_runs, success_count):
            placements = [run["experiment"].get("placement_id") for run in total_runs]
            independent = bool(placements) and all(placements) and len(set(placements)) == len(placements)
            return {"successes": success_count, "n": len(total_runs),
                    "wilson_95": wilson(success_count, len(total_runs)) if independent else None}

        tracking = Counter(row["tracking_status"] for run in members for row in run["samples"]
                           if row["event"] == "tracking_frame")
        holes_started = sum(row["event"] == "hole_start" for run in members for row in run["samples"])
        holes_completed = sum(row["event"] == "hole_complete" for run in members for row in run["samples"])
        result.append({"group": key, "runs": len(members), "outcomes": dict(Counter(run["outcome"] for run in members)),
                       "program_completion": tally(completed, sum(run["outcome"] == "reported_success" for run in completed)),
                       "independent_quality": tally([run for run, _ in inspected], sum(row["quality_pass"] for _, row in inspected)),
                       "first_pass": tally([run for run, _ in first_pass], sum(row["first_pass"] for _, row in first_pass)),
                       "hole_program_completion": {"successes": holes_completed, "n": holes_started},
                       "hole_independent_quality": {"successes": sum(row["quality_pass"] for row in hole_checks), "n": len(hole_checks)},
                       "tracking_frame_status": dict(tracking),
                       "observed_first_pass": dict(Counter(str(row["first_pass"]).lower() for _, row in inspected if row["first_pass"] is not None)),
                       "failures_by_event": dict(Counter(run["failure_event"] for run in members if run["failure_event"])),
                       "manual_intervention": dict(Counter(str(row["manual_intervention"]).lower() for _, row in inspected
                                                           if row["manual_intervention"] is not None))})
    return result


def continuous_summary(values):
    observed = [float(value) for value in values if value is not None and math.isfinite(value)]
    if not observed:
        return dict(n=0, median=None, q1=None, q3=None, iqr=None, p95=None)
    q1, median, q3, p95 = map(float, np.percentile(observed, [25, 50, 75, 95]))
    return dict(n=len(observed), median=median, q1=q1, q3=q3, iqr=q3-q1, p95=p95)


def paired_comparisons(runs, *, seed=0, resamples=2000):
    """Pair tasks by initial-condition ID, resampling whole declared blocks."""
    groups = defaultdict(list)
    for run in runs:
        key = tuple(value for index, value in enumerate(run["group"]) if index != 2)
        groups[key].append(run)
    rng = np.random.default_rng(seed)
    comparisons = []
    for key, members in sorted(groups.items()):
        methods = sorted({run["group"][2] for run in members})
        for method_a, method_b in combinations(methods, 2):
            pairs = defaultdict(lambda: defaultdict(list))
            for run in members:
                pair_id = run["experiment"].get("paired_initial_id")
                if pair_id and run["group"][2] in (method_a, method_b):
                    pairs[pair_id][run["group"][2]].append(run)
            unique = [(pair_id, item[method_a][0], item[method_b][0]) for pair_id, item in sorted(pairs.items())
                      if len(item[method_a]) == len(item[method_b]) == 1]
            for metric in ("completed_time_s", "xy_error_mm", "physical_error_mm", "angle_error_deg"):
                differences = []
                for pair_id, a, b in unique:
                    if metric == "completed_time_s":
                        values = [run["elapsed_s"] if run["outcome"] == "reported_success" else None for run in (a, b)]
                    else:
                        values = [next((row.get(metric) for row in run["inspection"] if row["hole_index"] is None), None)
                                  for run in (a, b)]
                    if any(value is None for value in values):
                        continue
                    blocks = [run["experiment"].get("block_id") for run in (a, b)]
                    placements = [run["experiment"].get("placement_id") for run in (a, b)]
                    block = tuple(blocks) if any(blocks) else tuple(placements) if all(placements) else (pair_id,)
                    differences.append(dict(pair_id=pair_id, run_a=a["run_id"], run_b=b["run_id"],
                                            value_a=values[0], value_b=values[1], difference=values[1]-values[0], block=block))
                if not differences:
                    continue
                clusters = defaultdict(list)
                for row in differences:
                    clusters[row["block"]].append(row["difference"])
                blocks = list(clusters.values())
                interval = None
                if len(blocks) >= 2:
                    medians = [np.median([value for index in rng.integers(len(blocks), size=len(blocks))
                                          for value in blocks[index]]) for _ in range(resamples)]
                    interval = list(map(float, np.percentile(medians, [2.5, 97.5])))
                comparisons.append(dict(group=key, method_a=method_a, method_b=method_b, metric=metric,
                                        difference_definition="B - A", pairs=differences,
                                        ambiguous_or_unmatched_pairs=len(pairs)-len(unique),
                                        difference=continuous_summary(row["difference"] for row in differences),
                                        independent_blocks=len(blocks), median_difference_95=interval,
                                        bootstrap_seed=seed, bootstrap_resamples=resamples))
    return comparisons
