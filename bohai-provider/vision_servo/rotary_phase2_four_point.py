"""回转工件第二阶段：四点 XY/yaw 视觉伺服与放置。

目标孔环使用 base_hole_circle_fit，配置和 UV 会话衔接 rotary_magnet_pick.py。
"""

from phase2_four_point import main as run_place
from rotary_magnet_pick import rotary_paths
from run_logging import enable_run_logging


def main(argv=None) -> int:
    return run_place(argv, configuration_paths=rotary_paths, default_piece="回转工件")


if __name__ == "__main__":
    enable_run_logging(__file__)
    raise SystemExit(main())
