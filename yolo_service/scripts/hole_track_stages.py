"""孔位编号追踪接口（HoleTracker）方法演示图生成脚本。

调用生产代码 ``app.services.tracking.HoleTracker`` 与
``app.services.detection.circle_fit_quality``，在合成的一圈孔帧序列上
分阶段落盘过程图，用于方法文档配图。所有图内标注与
``circle_refine_stages.py`` 风格一致（英文标签）。

运行::

    python scripts/hole_track_stages.py

输出: paper_outputs/hole_tracking_demo/01~07_*.png，并在控制台打印
每帧的追踪结果摘要（供文档引用数值）。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from app.services.tracking import HoleTracker  # noqa: E402
from app.services.detection import circle_fit_quality  # noqa: E402

OUT = REPO / "paper_outputs" / "hole_tracking_demo"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------- synthetic scene ----------------
IMG_W = IMG_H = 480.0
C0 = np.array([240.0, 240.0])     # true workpiece center
R0 = 150.0                        # true hole ring radius
N_HOLES = 7
BASE_ANGLES = [k * 360.0 / N_HOLES for k in range(N_HOLES)]
RNG = np.random.default_rng(20261021)


def frame_holes(rotate_deg: float, occlude=(), jitter: float = 0.6):
    """生成一帧观测: 工件整体旋转 rotate_deg, 遮挡 occlude 集合中的孔."""
    holes = []
    for k, a in enumerate(BASE_ANGLES):
        if k in occlude:
            continue
        ang = math.radians(a + rotate_deg)
        cx = C0[0] + R0 * math.cos(ang) + float(RNG.normal(0, jitter))
        cy = C0[1] + R0 * math.sin(ang) + float(RNG.normal(0, jitter))
        holes.append({"conf": 0.90 + 0.02 * (k % 5), "center_x": cx, "center_y": cy})
    return holes


def fit_center(holes):
    pts = [[h["center_x"], h["center_y"]] for h in holes]
    (cx, cy, r), q = circle_fit_quality(pts)
    return cx, cy, r, q


def polar_angle(cx, cy, h):
    return math.degrees(math.atan2(h["center_y"] - cy, h["center_x"] - cx)) % 360.0


# ---------------- drawing helpers ----------------
BG = "#2f3437"
RING = "#444b52"
HOLE_FC = "#cfd8dc"
FIT_C = "#26c6da"
ID_C = "#66bb6a"
MISS_C = "#ffa726"
NEW_C = "#ef5350"


def draw_scene(ax, holes, center=None, radius=None, title=""):
    ax.set_facecolor(BG)
    ax.add_patch(Circle((240, 240), 205, fc=RING, ec="#5a636b", lw=1.5, zorder=1))
    ax.add_patch(Circle((240, 240), 92, fc="#22272b", ec="#5a636b", lw=1.2, zorder=2))
    if center is not None and radius is not None:
        ax.add_patch(Circle((center[0], center[1]), radius, fill=False,
                            ec=FIT_C, ls="--", lw=1.6, zorder=3))
        ax.plot(*center, "+", color=FIT_C, ms=14, mew=2.2, zorder=6)
    for h in holes:
        ax.add_patch(Circle((h["center_x"], h["center_y"]), 11,
                            fc=HOLE_FC, ec="#90a4ae", lw=1.2, zorder=4))
    ax.set_xlim(0, IMG_W); ax.set_ylim(IMG_H, 0)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, color="#eee", fontsize=11)


def annotate_id(ax, hole_id, x, y, angle_deg, color=ID_C, extra=""):
    ax.annotate(f"#{hole_id}\n{angle_deg:.1f}$^\\circ$",
                xy=(x, y), xytext=(x, y - 30), ha="center",
                color=color, fontsize=9, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=color, lw=0.9))


def ring_pos(angle_deg, radius):
    a = math.radians(angle_deg)
    return 240 + radius * math.cos(a), 240 + radius * math.sin(a)


# ---------------- run demo sequence ----------------
tracker = HoleTracker()  # production defaults: max_angle_diff=45, max_missed_frames=3
print("HoleTracker params: max_angle_diff=45.0 deg, max_missed_frames=3")

f1 = frame_holes(0.0, occlude=())
c1x, c1y, r1, q1 = fit_center(f1)
res1 = tracker.update(f1, c1x, c1y)
print("\n== Frame 1 (anchor) ==")
print(f"fit circle: center=({c1x:.2f},{c1y:.2f}) r={r1:.2f} quality={q1['reason'] or 'valid'}")
for h in res1:
    print(f"  hole_id={h['hole_id']} angle={h['angle_deg']:.2f} "
          f"center=({h['center_x']:.2f},{h['center_y']:.2f}) missing={h['missing']}")

# --- fig 01: detection + circle fit + anchor by polar angle ---
fig, ax = plt.subplots(figsize=(7.4, 5.9), dpi=150)
fig.patch.set_facecolor(BG)
draw_scene(ax, f1, (c1x, c1y), r1,
           "Frame 1: YOLO holes + fitted circle, anchor IDs by polar angle (asc)")
for h in res1:
    ax.annotate("", xy=ring_pos(h["angle_deg"], R0 - 26),
                xytext=(c1x, c1y),
                arrowprops=dict(arrowstyle="-|>", color="#78909c", lw=0.8, alpha=0.7))
    annotate_id(ax, h["hole_id"], h["center_x"], h["center_y"], h["angle_deg"])
ax.text(6, 470, "IDs assigned by ascending polar angle about fitted center",
        color="#b0bec5", fontsize=9)
ax.text(6, 456, f"fit center=({c1x:.1f}, {c1y:.1f})  r={r1:.1f}px  (Kasa LS, quality-gated)",
        color="#b0bec5", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "01_anchor.png", facecolor=BG)
plt.close(fig)

# --- frame 2: rotate +25 deg ---
ROT = 25.0
f2 = frame_holes(ROT, occlude=())
c2x, c2y, r2, q2 = fit_center(f2)
# snapshot pre-association track angles for cost matrix visualization
pre_angles = {tid: t["angle"] for tid, t in tracker._tracks.items()}
obs_angles2 = [polar_angle(c2x, c2y, h) for h in f2]

print("\n== Frame 2 (rotate +25 deg) ==")
print(f"fit circle: center=({c2x:.2f},{c2y:.2f}) r={r2:.2f}")
print("track angles:", {k: round(v, 1) for k, v in sorted(pre_angles.items())})
print("obs angles:  ", [round(a, 1) for a in obs_angles2])

res2 = tracker.update(f2, c2x, c2y)
for h in res2:
    print(f"  hole_id={h['hole_id']} angle={h['angle_deg']:.2f} missing={h['missing']}")

# --- fig 02: frame 2 observations ---
fig, ax = plt.subplots(figsize=(7.4, 5.9), dpi=150)
fig.patch.set_facecolor(BG)
draw_scene(ax, f2, (c2x, c2y), r2, "Frame 2: workpiece rotated +25 deg, rebuild polar observations")
for h in res2:
    annotate_id(ax, h["hole_id"], h["center_x"], h["center_y"],
                polar_angle(c2x, c2y, h), color="#90a4ae")
ax.text(6, 470, "every hole shifted ~+25 deg in polar angle (with small jitter)",
        color="#b0bec5", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "02_frame2_obs.png", facecolor=BG)
plt.close(fig)

# --- fig 03: circular-angle cost matrix + hungarian assignment ---
tids = sorted(pre_angles)
ta = [pre_angles[t] for t in tids]
cost = np.zeros((len(ta), len(obs_angles2)))
for a, x in enumerate(ta):
    for b, y in enumerate(obs_angles2):
        d = abs(x - y)
        cost[a, b] = min(d, 360.0 - d)
row, col = linear_sum_assignment(cost)
print("\n== cost matrix (tracks x obs), circular angle diff ==")
print(np.round(cost, 1))
print("hungarian assignment:", [(tids[a], b) for a, b in zip(row, col)])
print("max assigned cost:", max(cost[a, b] for a, b in zip(row, col)))

fig, (axm, axr) = plt.subplots(1, 2, figsize=(9.6, 5.6), dpi=150)
fig.patch.set_facecolor(BG)
im = axm.imshow(cost, cmap="viridis_r", vmin=0, vmax=180)
axm.set_xticks(range(len(obs_angles2)))
axm.set_xticklabels([f"obs{b}" for b in range(len(obs_angles2))], fontsize=8)
axm.set_yticks(range(len(tids)))
axm.set_yticklabels([f"trk#{t}" for t in tids], fontsize=8)
axm.set_title("cost = circular angle diff (deg)", color="#eee", fontsize=11)
for a in range(cost.shape[0]):
    for b in range(cost.shape[1]):
        axm.text(b, a, f"{cost[a, b]:.0f}", ha="center", va="center", fontsize=7.5,
                 color="white" if cost[a, b] > 90 else "black")
for a, b in zip(row, col):
    axm.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False,
                                ec="#ffca28", lw=2.4))
for cb in [0.25, 0.55, 0.85]:
    axm.axhline(cb * cost.shape[0] - 0.5, color="#555", lw=0.4)
    axm.axvline(cb * cost.shape[1] - 0.5, color="#555", lw=0.4)
fig.colorbar(im, ax=axm, fraction=0.046)
axm.set_facecolor("#22272b")

draw_scene(axr, f2, (c2x, c2y), r2, "global one-to-one assignment")
for a, b in zip(row, col):
    tid = tids[a]
    h = f2[b]
    ang = polar_angle(c2x, c2y, h)
    x0, y0 = ring_pos(pre_angles[tid], R0 - 40)
    axr.annotate("", xy=(h["center_x"], h["center_y"]), xytext=(x0, y0),
                 arrowprops=dict(arrowstyle="->", color="#ffca28", lw=1.2, alpha=0.85))
axr.text(6, 470, "yellow cells = hungarian minimum-cost matching (all <= 45 deg gate)",
         color="#b0bec5", fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "03_cost_matrix.png", facecolor=BG)
plt.close(fig)

# --- fig 04: association result, stable IDs ---
fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.6, 5.6), dpi=150)
fig.patch.set_facecolor(BG)
draw_scene(axa, f1, (c1x, c1y), r1, "frame 1 (anchor)")
for h in res1:
    annotate_id(axa, h["hole_id"], h["center_x"], h["center_y"], h["angle_deg"])
draw_scene(axb, f2, (c2x, c2y), r2, "frame 2: IDs preserved under +25 deg rotation")
for h in res2:
    annotate_id(axb, h["hole_id"], h["center_x"], h["center_y"],
                polar_angle(c2x, c2y, h))
axb.text(6, 470, f"same hole_id per hole; max assigned cost {max(cost[a, b] for a, b in zip(row, col)):.1f} deg",
         color="#b0bec5", fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "04_match_result.png", facecolor=BG)
plt.close(fig)

# --- frames 3..6: occlude holes 2 and 5 (4 consecutive miss frames) ---
OCC = {2, 5}
miss_frames = []
for fi in range(4):
    fh = frame_holes(ROT, occlude=OCC)
    cx, cy, r, q = fit_center(fh)
    miss_frames.append(tracker.update(fh, cx, cy))
print("\n== Frames 3-6 (holes #2/#5 occluded for 4 consecutive frames) ==")
for i, res in enumerate(miss_frames, start=3):
    states = {h["hole_id"]: ("M" if h["missing"] else "ok") for h in res}
    print(f"  frame {i}: {states}")
    for h in res:
        if h["missing"]:
            print(f"    hole_id={h['hole_id']} MISSING (angle={h['angle_deg']:.1f})")

# find which tracked ids are the occluded ones
occ_ids = sorted(set(tids) - {h["hole_id"] for h in miss_frames[0] if not h["missing"]})
print("occluded ids:", occ_ids)

# --- fig 05: missing tracks kept (frame 3) ---
fig, ax = plt.subplots(figsize=(7.4, 5.9), dpi=150)
fig.patch.set_facecolor(BG)
f3 = frame_holes(ROT, occlude=OCC)
c3x, c3y, r3, _ = fit_center(f3)
draw_scene(ax, f3, (c3x, c3y), r3, "Frame 3: two holes occluded -> tracks kept, marked missing")
for h in miss_frames[0]:
    if h["missing"]:
        x, y = h["center_x"], h["center_y"]
        ax.add_patch(Circle((x, y), 11, fill=False, ec=MISS_C, ls="--", lw=2.0, zorder=5))
        ax.annotate(f"#{h['hole_id']} missing\n(misses=1, angle kept)",
                    xy=(x, y), xytext=(x, y - 34), ha="center",
                    color=MISS_C, fontsize=9, fontweight="bold")
    else:
        annotate_id(ax, h["hole_id"], h["center_x"], h["center_y"], h["angle_deg"])
ax.text(6, 470, "missing tracks keep their ID and last angle for max_missed_frames=3 frames",
        color="#b0bec5", fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "05_missing.png", facecolor=BG)
plt.close(fig)

# --- fig 06: after 4 misses -> dropped; reappearance gets new IDs ---
f7 = frame_holes(ROT, occlude=())
c7x, c7y, r7, _ = fit_center(f7)
res7 = tracker.update(f7, c7x, c7y)
print("\n== Frame 7 (occluded holes reappear) ==")
for h in res7:
    print(f"  hole_id={h['hole_id']} angle={h['angle_deg']:.2f}")

kept_ids = {h["hole_id"] for h in res7 if h["hole_id"] <= N_HOLES}
new_ids = {h["hole_id"] for h in res7 if h["hole_id"] > N_HOLES}
print(f"kept ids: {sorted(kept_ids)}, re-appeared as new ids: {sorted(new_ids)}")

fig, (axl, axr2) = plt.subplots(1, 2, figsize=(9.6, 5.6), dpi=150)
fig.patch.set_facecolor(BG)
draw_scene(axl, f7, (c7x, c7y), r7, "Frame 7: occluded holes reappear with NEW ids")
for h in res7:
    col = NEW_C if h["hole_id"] > N_HOLES else ID_C
    annotate_id(axl, h["hole_id"], h["center_x"], h["center_y"], h["angle_deg"], color=col)
axl.text(6, 470, f"red = new ids {sorted(new_ids)} (old ids {occ_ids} dropped after misses>3)",
         color="#b0bec5", fontsize=8.5)

axr2.set_facecolor("#22272b")
axr2.axis("off")
axr2.set_title("misses counter per frame", color="#eee", fontsize=11)
rows = [("frame", *[f"F{i}" for i in range(3, 8)]),
        (f"#{occ_ids[0]}", "1", "2", "3", "drop", "-"),
        (f"#{occ_ids[1]}", "1", "2", "3", "drop", "-"),
        ("others", "ok", "ok", "ok", "ok", "ok")]
tbl = axr2.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="center")
tbl.scale(1, 1.7)
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("#555")
    cell.set_facecolor("#2f3437" if r else "#37474f")
    cell.set_text_props(color="#eee", fontsize=9)
    if r and c in (4, 5) and r in (1, 2):
        cell.set_facecolor("#5d4037")
fig.tight_layout()
fig.savefig(OUT / "06_drop_newid.png", facecolor=BG)
plt.close(fig)

# --- fig 07: degraded path update_nearest (single hole, no circle) ---
single = frame_holes(ROT, occlude=set(range(N_HOLES)) - {4})  # only hole k=4 visible
resn = tracker.update_nearest(single, IMG_W, IMG_H)
print("\n== Degraded path update_nearest (1 hole visible, no circle fittable) ==")
for h in resn:
    print(f"  matched hole_id={h['hole_id']} angle={h['angle_deg']:.2f} "
          f"center=({h['center_x']:.2f},{h['center_y']:.2f}) missing={h['missing']}")
print("note: update_nearest is read-only, does not advance misses or add tracks")

fig, ax = plt.subplots(figsize=(7.4, 5.9), dpi=150)
fig.patch.set_facecolor(BG)
draw_scene(ax, single, title="Degraded path (<3 holes): track nearest-to-center hole only")
s = single[0]
ang = polar_angle(tracker._center_x, tracker._center_y, s)
ax.plot(IMG_W / 2, IMG_H / 2, "x", color="#ffca28", ms=12, mew=2.2, zorder=6)
ax.annotate("", xy=(s["center_x"], s["center_y"]),
            xytext=(IMG_W / 2, IMG_H / 2),
            arrowprops=dict(arrowstyle="-|>", color="#ffca28", lw=1.3))
match_id = resn[0]["hole_id"]
ax.annotate(f"matched #{match_id} by polar angle\n(read-only, no state change)",
            xy=(s["center_x"], s["center_y"]), xytext=(s["center_x"], s["center_y"] - 34),
            ha="center", color=ID_C, fontsize=9, fontweight="bold")
ax.text(6, 470, "reference center = last fitted circle center, else image center (x marker)",
        color="#b0bec5", fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "07_nearest_path.png", facecolor=BG)
plt.close(fig)

print("\nfigures ->", OUT)
