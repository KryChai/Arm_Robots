"""回转工件整圈锁付入口，默认使用 Hole11。"""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import robot_esd_pick_assembly_task as assembly


def add_task_arguments(parser):
    assembly.add_task_arguments(parser)
    parser.description = "回转工件整圈锁付（默认 Hole11）"


def main(argv=None):
    return assembly.run_cli(argv, add_arguments=add_task_arguments)


if __name__ == "__main__":
    from run_logging import enable_run_logging

    enable_run_logging(__file__)
    raise SystemExit(main())
