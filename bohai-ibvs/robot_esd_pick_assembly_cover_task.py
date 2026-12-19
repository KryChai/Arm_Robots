"""兼容原盖板启动命令，流程入口和示教点位于 cover_assembly。"""

from cover_assembly.workflow import main


if __name__ == "__main__":
    from run_logging import enable_run_logging

    enable_run_logging(__file__)
    raise SystemExit(main())
