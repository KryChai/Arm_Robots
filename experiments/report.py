"""Rebuild summary statistics and a figure from the published CSV extracts."""
import csv
from pathlib import Path
from statistics import median
from collections import Counter

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / "data" / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def summarize():
    for n in ("4", "6"):
        rows = [r for r in read("placement") if r["folder_points"] == n]
        event = "uv_" + {"4": "four", "6": "six"}[n] + "_point_verify"
        px = [float(r["error_px"]) for r in rows if r["verify"] == event and r["passed"] == "1"]
        print(n, "points:", len(rows), Counter((r["verify"], r["passed"]) for r in rows),
              "median px (matching pass):", round(median(px), 3))
    done = [r for r in read("alignment") if r["last_event"] == "alignment_complete"]
    print("Alignment:", len(done), "completed, median px:",
          round(median(float(r["last_fine_px"]) for r in done), 3))
    for group in ("M1", "M2", "M3", "M4-1"):
        rows = [r for r in read("jacobian") if r["group"] == group]
        px = [float(r["final_px"]) for r in rows if r["final_px"]]
        print(group, "success:", sum(int(r["success"]) for r in rows),
              "/", len(rows), "finite:", len(px), "median px:", round(median(px), 3))
    for batch in (4, 8, 16, 32):
        print("Last epoch:", [r for r in read("training") if int(r["batch"]) == batch][-1])


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    navy = "#112f47"
    colors = ["#116a9c", "#cb6035", "#078579", "#794db0"]
    plt.rcParams.update({"font.size": 11, "text.color": navy, "axes.labelcolor": navy,
                         "xtick.color": navy, "ytick.color": navy})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    a, b = axes
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#deE7ED")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
    a.set_title("A    Detection  /  validation mAP50–95", loc="left", weight="bold", pad=16)
    for batch, color in zip([4, 8, 16, 32], colors):
        rows = [r for r in read("training") if int(r["batch"]) == batch]
        x = [int(r["epoch"]) for r in rows]
        y = [float(r["map50_95"]) for r in rows]
        a.plot(x, y, lw=1.7, color=color, label=f"batch {batch} · {rows[0]['imgsz']} px")
        a.scatter(x[-1], y[-1], s=32, color=color)
    a.set_xlabel("Epoch")
    a.set_ylim(.68, .96)
    a.legend(frameon=False, loc="lower right", fontsize=10)
    b.set_title("B    Jacobian trials  /  final error (px)", loc="left", weight="bold", pad=16)
    for x, group in enumerate(["M1", "M2", "M3", "M4-1"]):
        rows = [r for r in read("jacobian") if r["group"] == group]
        for j, r in enumerate(rows):
            if not r["final_px"]:
                continue
            ok = r["success"] == "1"
            b.scatter(x + (j - 2.5) * .09, float(r["final_px"]), marker="o" if ok else "x",
                      s=40, color=colors[2] if ok else colors[1])
    b.set_yscale("log")
    b.set_ylim(.8, 220)
    b.set_yticks([1, 2, 5, 10, 20, 50, 100, 200])
    b.yaxis.set_major_formatter(ScalarFormatter())
    b.minorticks_off()
    b.set_xticks(range(4), ["M1", "M2", "M3", "M4-1*"])
    b.set_xlabel("* Folder label, one missing value")
    for mark, color, name in [("o", colors[2], "Success"), ("x", colors[1], "Failure")]:
        b.scatter([], [], marker=mark, color=color, label=name)
    b.legend(frameon=False, loc="upper left")
    fig.savefig(ROOT / "results.png", dpi=150)


if __name__ == "__main__":
    summarize()
    plot()
