"""Render schema-v2 RingByteTracker replay metrics; no fixed datasets or conclusions."""
import argparse
import json
from pathlib import Path


def generate(run, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if summary.get("schema_version") != 2:
        raise ValueError("需要新版 RingByteTracker schema_version=2 结果，请重新回放")
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    out.mkdir(parents=True, exist_ok=True)
    for index, sequence in enumerate(summary["sequences"], 1):
        selected = [r for r in rows if r["group"] == sequence["group"] and r["hole_size"] == sequence["hole_size"]]
        fig, axes = plt.subplots(3, 1, figsize=(11, 9))
        frames = [r["frame"] for r in selected]
        axes[0].plot(frames, [r["n_holes"] for r in selected], label="hole candidates")
        axes[0].plot(frames, [r["n_bolts"] for r in selected], label="bolt candidates")
        axes[0].plot(frames, [len(r["out_visible"]) for r in selected], label="visible output holes")
        axes[0].set_ylabel("count")
        axes[0].legend()
        for row in selected:
            axes[1].scatter([row["frame"]] * len(row["out_visible"]), row["out_visible"], c="green", s=12)
            axes[1].scatter([row["frame"]] * len(row["out_missing"]), row["out_missing"], c="orange", marker="x", s=16)
        axes[1].set_ylabel("public hole_id")
        axes[1].set_title("Output lifecycle (green=visible, orange=last observation retained)")
        for key in ("frame_total_ms", "yolo_predict_ms", "track_ms"):
            pairs = [(r["frame"], r["timings_ms"][key]) for r in selected if key in r["timings_ms"]]
            axes[2].plot([x for x, _ in pairs], [y for _, y in pairs], label=key)
        axes[2].set_ylabel("milliseconds")
        axes[2].set_xlabel("frame")
        axes[2].legend()
        for ax in axes:
            ax.grid(alpha=.2)
        fig.suptitle(f"Sequence {sequence['group']} / hole{sequence['hole_size']} / RingByteTracker")
        fig.tight_layout()
        fig.savefig(out / f"sequence_{index:03d}_hole{sequence['hole_size']}.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="生成当前追踪回放报告图")
    parser.add_argument("--run", type=Path, default=Path("runs/hole_track_eval/all_data"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    generate(args.run, args.out or args.run / "figures")


if __name__ == "__main__":
    main()
