"""Render hole observations and the locked target from recorded tracking frames."""

import math

from plot_panels import columns, finish, header, layout, text


VISIBLE = "#009E73"
TARGET = "#D55E00"
UNAVAILABLE = "#BA4273"
USABLE_STATES = ("locked", "tracked")
ZH = {
    "Distance to image center": "到图像中心的距离",
    "Nearest visible hole": "最近可见空孔",
    "Locked target": "锁定目标",
    "No usable target": "目标不可用",
    "Tracking frame": "追踪帧",
    "Distance (px)": "距离（px）",
    "Target by frame": "各帧的目标孔位",
    "Hole ID": "孔位 ID",
    "Lock acquired": "首次锁定",
    "Tracked": "追踪中",
    "Assembly complete": "装配完成",
    "First lock": "首次锁定",
    "Target unavailable": "目标不可用",
    "Latest frame": "最新帧",
    "Frame": "帧",
    "Image u (px)": "图像 u（px）",
    "Image v (px)": "图像 v（px）",
    "No frame image coordinates": "无帧图像坐标",
    "locked": "锁定",
    "tracked": "已追踪",
    "target_missing": "目标漏检",
    "position_rejected": "位置拒绝",
    "no_target": "无目标",
    "capture_failed": "采图失败",
    "request_failed": "请求失败",
    "protocol_error": "协议错误",
}


def tracking_frames(run):
    return [row for row in run.rows if row["event"] == "tracking_frame"]


def _label(key, language):
    return ZH.get(key, key) if language == "zh" else key.replace("_", " ")


def _draw_history(ax, ids, run, frames, x_axis, language):
    from matplotlib.ticker import MaxNLocator

    field = "elapsed_s" if x_axis == "time" else "tracking_frame"
    xlabel = text("Elapsed time (s)", language) if x_axis == "time" else _label("Tracking frame", language)
    nearest, distances = [], []
    unavailable_x = []
    for row in frames:
        visible = [hole for hole in row["tracking_holes"] or () if hole["status"] == "visible"]
        nearest.append({**row, "distance": min((hole["distance_px"] for hole in visible), default=math.nan)})
        target_distance = math.nan
        if row["tracking_status"] in USABLE_STATES:
            target_distance = next((hole["distance_px"] for hole in visible
                                    if hole["hole_id"] == row["target_hole_id"]), math.nan)
        else:
            unavailable_x.append(row[field])
        distances.append({**row, "distance": target_distance})

    x = columns(frames, field)
    ax.plot(x, columns(nearest, "distance"), ".--", color=VISIBLE, label=_label("Nearest visible hole", language))
    ax.plot(x, columns(distances, "distance"), "o-", color=TARGET, ms=3.5, label=_label("Locked target", language))
    if unavailable_x:
        ax.scatter(unavailable_x, [.06] * len(unavailable_x), transform=ax.get_xaxis_transform(),
                   color=UNAVAILABLE, marker="x", label=_label("No usable target", language), zorder=4)
    ax.set_ylim(bottom=0)
    finish(ax, _label("Distance to image center", language), "", _label("Distance (px)", language))
    ax.tick_params(labelbottom=False)

    with_id = [row for row in frames if math.isfinite(row["target_hole_id"])]
    for states, marker, color, label in (
            (("locked",), "D", TARGET, "Lock acquired"),
            (("tracked",), "o", TARGET, "Tracked"),
            (None, "x", UNAVAILABLE, "No usable target")):
        samples = [row for row in with_id if (row["tracking_status"] in states if states is not None
                                             else row["tracking_status"] not in USABLE_STATES)]
        if samples:
            ids.scatter([row[field] for row in samples], [row["target_hole_id"] for row in samples],
                        marker=marker, c=color, s=22, label=_label(label, language), zorder=4)
    last_frame_by_cycle = {row["hole_index"]: row["tracking_frame"] for row in with_id}
    completed = [row for row in run.rows if row["event"] == "hole_complete"
                 and math.isfinite(row["target_hole_id"]) and row["hole_index"] in last_frame_by_cycle]
    if completed:
        complete_x = [row["elapsed_s"] if x_axis == "time" else last_frame_by_cycle[row["hole_index"]] + .32
                      for row in completed]
        ids.scatter(complete_x, [row["target_hole_id"] for row in completed], marker="s", facecolors="none",
                    edgecolors=VISIBLE, s=45, label=_label("Assembly complete", language), zorder=5)
    if x_axis == "step":
        ids.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=2))
    target_ids = sorted({row["target_hole_id"] for row in with_id})
    ids.set_yticks(target_ids, labels=[f"#{target:g}" for target in target_ids])
    finish(ids, _label("Target by frame", language), xlabel, _label("Hole ID", language))


def _draw_frame(ax, row, caption, language):
    status = row["tracking_status"]
    target_id = row["target_hole_id"]
    target_label = f"#{target_id:g}" if math.isfinite(target_id) else "—"
    phase = text(row["phase"], language)
    ax.set_title(f"{_label(caption, language)} | {_label('Frame', language)} {row['tracking_frame']:g}"
                 f"\n{phase} · {target_label} · {_label(status, language)}")
    width, height = row["image_width_px"], row["image_height_px"]
    if not (math.isfinite(width) and math.isfinite(height) and width > 0 and height > 0):
        ax.text(.5, .5, _label("No frame image coordinates", language), ha="center", va="center",
                transform=ax.transAxes)
        ax.set_axis_off()
        return

    center = width / 2, height / 2
    for hole in row["tracking_holes"] or ():
        u, v = hole["u_px"], hole["v_px"]
        if u is None or v is None or not (0 <= u < width and 0 <= v < height):
            continue
        is_target = hole["hole_id"] == target_id
        accepted = is_target and status in USABLE_STATES
        visible = hole["status"] == "visible"
        if not visible and not is_target:
            continue
        color = TARGET if accepted else UNAVAILABLE if is_target else VISIBLE
        marker = "x" if is_target and not accepted else "o"
        if visible and (not is_target or accepted):
            ax.plot([center[0], u], [center[1], v], color=color, alpha=.9 if accepted else .35,
                    lw=1.5 if accepted else .7, zorder=2)
        ax.plot(u, v, marker=marker, color=color, mfc="none", ms=8 if is_target else 4, zorder=3)
        label = f"#{hole['hole_id']}"
        if accepted:
            label += f"  {hole['distance_px']:.1f} px"
        ax.annotate(label, (u, v), xytext=(-5 if u > center[0] else 5, 5), textcoords="offset points",
                    ha="right" if u > center[0] else "left", color=color, fontsize=8,
                    fontweight="bold" if is_target else "normal")
    ax.plot(*center, marker="+", color="#263746", ms=10, mew=1.2, zorder=5)
    ax.set(xlim=(0, width), ylim=(height, 0), xlabel=_label("Image u (px)", language),
           ylabel=_label("Image v (px)", language), aspect="equal")
    ax.grid(True, color="#E6E9ED", linewidth=.5)


def draw_tracking(fig, run, x_axis="step", language="en"):
    frames = tracking_frames(run)
    fig.clear()
    title = "孔位追踪与目标选择" if language == "zh" else "Hole tracking and target selection"
    header(fig, run, title, language)
    grid = fig.add_gridspec(3, 1, height_ratios=(1, .8, 1.65))
    distance = fig.add_subplot(grid[0])
    ids = fig.add_subplot(grid[1], sharex=distance)
    _draw_history(distance, ids, run, frames, x_axis, language)

    initial = next((row for row in frames if row["tracking_status"] == "locked"), frames[0])
    maps = [(initial, "First lock" if initial["tracking_status"] == "locked" else "Frame")]
    lost = next((row for row in reversed(frames)
                 if row["tracking_status"] in ("target_missing", "position_rejected")), None)
    if lost is not None and lost is not initial and lost is not frames[-1]:
        maps.append((lost, "Target unavailable"))
    if frames[-1] is not initial:
        maps.append((frames[-1], "Latest frame"))
    schematics = grid[2].subgridspec(1, len(maps))
    for col, (row, caption) in enumerate(maps):
        _draw_frame(fig.add_subplot(schematics[0, col]), row, caption, language)
    footer = ("＋ 图像中心。橙色为可用目标，紫色为不可用目标的位置标记。漏检坐标取自后端缓存。" if language == "zh"
              else "+ Image center. Orange marks the usable target. Purple marks unavailable coordinates from rejection or the tracker cache.")
    layout(fig, footer, language)
