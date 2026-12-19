"""第一阶段、第二阶段模块及逐步执行入口。"""
if __name__ == "__main__":
    from run_logging import enable_run_logging
    enable_run_logging(__file__)

from workflow import main

if __name__ == "__main__":
    raise SystemExit(main())
