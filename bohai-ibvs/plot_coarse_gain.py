#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""绘制第一阶段视觉伺服的动态增益曲线。

运行：python plot_coarse_gain.py
默认输出：同目录下的 coarse_gain_curve.png

参数从 robot_esd_pick_assembly_task.py 的常量读取，不导入机械臂 SDK，
因此只需要 numpy 和 matplotlib 就能生成图片。
"""

import argparse
import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SOURCE_FILE = Path(__file__).with_name("robot_esd_pick_assembly_task.py")
DEFAULT_OUTPUT = Path(__file__).with_name("coarse_gain_curve.png")
PARAMETER_NAMES = (
    "COARSE_ALIGN_TOL_PX",
    "COARSE_GAIN_MIN",
    "COARSE_GAIN_MAX",
    "COARSE_GAIN_SCALE_PX",
)


def read_gain_parameters(source_path=SOURCE_FILE):
    """从任务脚本读取数值常量，避免绘图脚本维护另一份参数。"""
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    parameters = {}
    for statement in tree.body:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            continue
        target = statement.targets[0]
        if isinstance(target, ast.Name) and target.id in PARAMETER_NAMES:
            value = ast.literal_eval(statement.value)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{target.id} 必须是数值常量")
            parameters[target.id] = float(value)
    missing = set(PARAMETER_NAMES) - parameters.keys()
    if missing:
        raise ValueError(f"任务脚本缺少动态增益参数：{', '.join(sorted(missing))}")
    tolerance, gain_min, gain_max, scale = (parameters[name] for name in PARAMETER_NAMES)
    if (not np.all(np.isfinite([tolerance, gain_min, gain_max, scale]))
            or tolerance <= 0 or not 0 < gain_min <= gain_max < 1 or scale <= 0):
        raise ValueError("任务脚本中的动态增益参数无效")
    return parameters


def gain_at_distance(distance_px, parameters):
    """与 RobotESDPickAssemblyTask._coarse_gain 使用相同的指数公式。"""
    from photo_coarse_control import exponential_gain
    d = np.asarray(distance_px, dtype=float)
    return np.asarray([exponential_gain(float(v),tolerance=parameters["COARSE_ALIGN_TOL_PX"],
        minimum=parameters["COARSE_GAIN_MIN"],maximum=parameters["COARSE_GAIN_MAX"],
        scale=parameters["COARSE_GAIN_SCALE_PX"]) for v in d.flat]).reshape(d.shape)



def plot_gain(output=DEFAULT_OUTPUT, max_distance_px=1500.0):
    """左侧展示整个图像距离范围，右侧展示靠近中心时的曲线。"""
    if not np.isfinite(max_distance_px) or max_distance_px <= 0:
        raise ValueError("最大像素距离必须为正数")
    parameters = read_gain_parameters()
    tolerance = parameters["COARSE_ALIGN_TOL_PX"]
    distances = np.linspace(0, max_distance_px, 2001)
    gains = gain_at_distance(distances, parameters)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True,
                             constrained_layout=True)
    for axis in axes:
        axis.plot(distances, gains, color="#1768ac", linewidth=2.5)
        axis.axvline(tolerance, color="#d97706", linestyle="--",
                     linewidth=1.4, label=f"align threshold: {tolerance:g} px")
        axis.axhline(parameters["COARSE_GAIN_MIN"], color="#64748b",
                     linestyle=":", linewidth=1.2, label="minimum gain")
        axis.axhline(parameters["COARSE_GAIN_MAX"], color="#64748b",
                     linestyle=":", linewidth=1.2, label="maximum gain")
        axis.set_xlabel("Distance from image center d (px)")
        axis.set_ylabel("Coarse servo gain")
        axis.set_ylim(0, parameters["COARSE_GAIN_MAX"] * 1.1)
        axis.grid(alpha=0.25)

    axes[0].set_xlim(0, max_distance_px)
    axes[0].set_title("Full distance range")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[1].set_xlim(0, min(200.0, max_distance_px))
    axes[1].set_title("Near the image center")

    if max_distance_px >= 200:
        gain_200 = float(gain_at_distance(200, parameters))
        axes[0].scatter([200], [gain_200], color="#dc2626", zorder=5)
        axes[0].annotate(f"d=200 px, gain={gain_200:.3f}",
                         xy=(200, gain_200), xytext=(30, -28),
                         textcoords="offset points", fontsize=9,
                         arrowprops={"arrowstyle": "->", "color": "#dc2626"})

    fig.suptitle("Adaptive gain for coarse visual servo")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="输出 PNG 路径")
    parser.add_argument("--max-distance-px", type=float, default=1500.0,
                        help="图像距离横轴上限，默认 1500 px")
    arguments = parser.parse_args()
    output = plot_gain(arguments.output, arguments.max_distance_px)
    print(f"动态增益曲线已保存：{output.resolve()}")


if __name__ == "__main__":
    main()
