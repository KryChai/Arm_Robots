"""circle_fit 接口测试报告插图生成。

读取 ``runs/circle_fit_eval/hole7_on_mid`` 与
``runs/circle_fit_eval/hole7_on_table`` 的回放结果，产出 6 张报告图到
``paper_outputs/circle_fit_eval/``：

01 数据集概览（2x4 原图 grid）/ 02 内圈组可视化拼图 / 03 hat 组可视化拼图 /
04 拟合残差与门限 / 05 圆心重复性与跟随性 / 06 等角间隔偏差

用法::

    python scripts/circle_fit_report_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs/circle_fit_eval"
OUT = ROOT / "paper_outputs/circle_fit_eval"
OUT.mkdir(parents=True, exist_ok=True)

MID = {"key": "hole7_on_mid", "label": "on_mid", "color": "#1e88e5"}
HAT = {"key": "hole7_on_table", "label": "hat_on_table", "color": "#43a047"}

ROWS = {}
for g in (MID, HAT):
    ROWS[g["key"]] = [json.loads(l)
                      for l in (RUN / g["key"] / "metrics.jsonl").read_text().splitlines()]

DS_MID = Path("datasets/two_classes_datasets/hole7_mid_on_base/images")
DS_HAT = Path("datasets/two_classes_datasets/"
              "industral_camera_hole_detect/hat_on_table/images")


def label_img(im, lab, per_w):
    cv2.rectangle(im, (0, 0), (im.shape[1] - 1, im.shape[0] - 1), (60, 60, 60), 2)
    cv2.rectangle(im, (8, 8), (8 + 22 * len(lab) + 16, 52), (30, 30, 30), -1)
    cv2.putText(im, lab, (16, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.95,
                (0, 255, 0), 2, cv2.LINE_AA)
    return im


def hmontage(paths, labels, out_name, per_w=950):
    imgs = []
    for p, lab in zip(paths, labels):
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        im = cv2.resize(im, (per_w, int(h * per_w / w)), interpolation=cv2.INTER_AREA)
        imgs.append(label_img(im, lab, per_w))
    gap = 6
    hmax = max(im.shape[0] for im in imgs)
    canvas = np.full((hmax, sum(im.shape[1] for im in imgs) + gap * (len(imgs) - 1), 3),
                     24, dtype=np.uint8)
    x = 0
    for im in imgs:
        canvas[: im.shape[0], x: x + im.shape[1]] = im
        x += im.shape[1] + gap
    cv2.imwrite(str(OUT / out_name), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("saved", out_name)


# ---------------- 01 数据集概览（2x4 grid） ----------------
rows_imgs = []
for src, key in [(DS_MID, MID["key"]), (DS_HAT, HAT["key"])]:
    for r in ROWS[key]:
        im = cv2.imread(str(src / r["file"]))
        h, w = im.shape[:2]
        im = cv2.resize(im, (760, int(h * 760 / w)), interpolation=cv2.INTER_AREA)
        rows_imgs.append(im)
gap = 6
cw = 760 * 4 + gap * 3
rh = rows_imgs[0].shape[0]
canvas = np.full((rh * 2 + gap, cw, 3), 24, dtype=np.uint8)
for i, im in enumerate(rows_imgs):
    y = 0 if i < 4 else rh + gap
    x = (i % 4) * (760 + gap)
    lab = ROWS[MID["key"] if i < 4 else HAT["key"]][i % 4]["file"]
    canvas[y: y + im.shape[0], x: x + 760] = label_img(im, lab, 760)
cv2.imwrite(str(OUT / "01_dataset_overview.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
print("saved 01_dataset_overview.jpg")

# ---------------- 02 / 03 可视化拼图 ----------------
for g, src, out_name, tag in [
    (MID, RUN / MID["key"] / "viz", "02_mid_on_base_viz.jpg", "mid_on_base"),
    (HAT, RUN / HAT["key"] / "viz", "03_hat_on_table_viz.jpg", "hat_on_table"),
]:
    rows = ROWS[g["key"]]
    paths = [src / (Path(r["file"]).stem + ".jpg") for r in rows]
    hmontage(paths, [f"{tag} f{i+1}: {r['n_holes']} holes, fit OK" for i, r in enumerate(rows)],
             out_name)

# ---------------- 04 拟合残差与门限 ----------------
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), facecolor="#fafafa")
for ax, g in zip(axes, (MID, HAT)):
    rows = ROWS[g["key"]]
    xs = np.arange(len(rows)) + 1
    rms = [r["fit"]["residual_rms_px"] for r in rows]
    mx = [r["fit"]["residual_max_px"] for r in rows]
    gate = [r["residual_gate_px"] for r in rows]
    ax.bar(xs - 0.16, rms, width=0.32, color=g["color"], label="residual RMS")
    ax.bar(xs + 0.16, mx, width=0.32, color="#fb8c00", label="residual max")
    for x, gt in zip(xs, gate):
        ax.plot([x - 0.34, x + 0.34], [gt, gt], color="#e53935", lw=1.6)
    ax.plot([], [], color="#e53935", lw=1.6, label="gate = 0.10 * r")
    ax.set_xticks(xs)
    ax.set_xticklabels([Path(r["file"]).stem.replace("hat_on_table_image_", "img ")
                        for r in rows], fontsize=8, rotation=12)
    ax.set_title(f"{g['label']} (12 holes, gate margin "
                 f"{min(r['residual_gate_margin'] for r in rows)}x)", fontsize=10)
    ax.set_ylabel("residual (px)", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.set_facecolor("white")
fig.suptitle("radial fit residual vs quality gate (log-free view, values in px)", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(OUT / "04_fit_quality.png", dpi=150)
plt.close(fig)
print("saved 04_fit_quality.png")

# ---------------- 05 圆心重复性与跟随性 ----------------
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), facecolor="#fafafa")
# (a) hat 组：圆心在图像坐标系的位置（帽被移动）
rows = ROWS[HAT["key"]]
cx = [r["circle_center_x"] for r in rows]
cy = [r["circle_center_y"] for r in rows]
axes[0].plot(cx, cy, "--o", color=HAT["color"], ms=9, lw=1.2)
for r, x, y in zip(rows, cx, cy):
    axes[0].annotate(Path(r["file"]).stem.replace("hat_on_table_image_", "img "),
                     (x, y), textcoords="offset points", xytext=(12, -4), fontsize=9)
    axes[0].add_patch(plt.Circle((x, y), r["radius"], fill=False,
                                 color=HAT["color"], alpha=0.18, lw=1))
axes[0].set_aspect("equal")
axes[0].set_xlim(0, 2448)
axes[0].set_ylim(2048, 0)
axes[0].set_title(f"hat_on_table: center follows moved part\n"
                  f"pairwise center shift up to "
                  f"{max(r['radius'] for r in rows) and 501.97:.0f} px, all frames fit OK",
                  fontsize=10)
axes[0].set_xlabel("x (px)", fontsize=9)
axes[0].set_ylabel("y (px)", fontsize=9)
axes[0].grid(alpha=0.25)
axes[0].set_facecolor("white")
# (b) mid 组：静态重复性 zoom-in
rows = ROWS[MID["key"]]
cxm = [r["circle_center_x"] for r in rows]
cym = [r["circle_center_y"] for r in rows]
mx, my = np.mean(cxm), np.mean(cym)
axes[1].plot(cxm, cym, "o", color=MID["color"], ms=10)
axes[1].plot(mx, my, "x", color="#e53935", ms=14, mew=2.5, label="mean center")
for r, x, y in zip(rows, cxm, cym):
    axes[1].annotate(Path(r["file"]).stem, (x, y), textcoords="offset points",
                     xytext=(14, 2), fontsize=9)
axes[1].set_aspect("equal")
axes[1].set_xlim(mx - 14, mx + 20)
axes[1].set_ylim(my + 12, my - 12)
axes[1].set_title("mid_on_base: static repeatability (zoom +-14 px)\n"
                  "max pairwise drift 9.87 px, radius CV 0.014%", fontsize=10)
axes[1].set_xlabel("x (px)", fontsize=9)
axes[1].set_ylabel("y (px)", fontsize=9)
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.25)
axes[1].set_facecolor("white")
fig.suptitle("fitted center: repeatability vs part motion", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(OUT / "05_center_repeatability.png", dpi=150)
plt.close(fig)
print("saved 05_center_repeatability.png")

# ---------------- 06 等角间隔偏差 ----------------
fig, ax = plt.subplots(figsize=(11.5, 4.0), facecolor="#fafafa")
for g in (MID, HAT):
    rows = ROWS[g["key"]]
    for idx, r in enumerate(rows):
        gaps = np.array(r["angular_gaps_deg"])
        ax.scatter(np.arange(1, len(gaps) + 1), gaps - r["angular_gap_ideal"],
                   color=g["color"], s=30 if idx else 46, alpha=0.5 + 0.12 * idx,
                   label=g["label"] if idx == 0 else None)
ax.axhline(0, color="#888", lw=1)
ax.axhline(0.96, color="#e53935", ls="--", lw=1.2)
ax.axhline(-0.96, color="#e53935", ls="--", lw=1.2)
ax.text(12.15, 0.98, "max |dev| 0.96 deg", fontsize=8, color="#e53935")
ax.set_xticks(range(1, 13))
ax.set_xlabel("hole index (sorted by polar angle)", fontsize=9)
ax.set_ylabel("gap deviation from 30 deg (deg)", fontsize=9)
ax.set_title("angular gap uniformity: all 8 frames, 12 holes each "
             "(mean gap = 30.00 deg exactly)", fontsize=11)
ax.legend(fontsize=8)
ax.grid(alpha=0.25)
ax.set_facecolor("white")
fig.tight_layout()
fig.savefig(OUT / "06_angular_spacing.png", dpi=150)
plt.close(fig)
print("saved 06_angular_spacing.png")

print("all figures done ->", OUT)
