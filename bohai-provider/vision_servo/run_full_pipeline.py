"""第一阶段取件 → 四点或六点 UV 对齐 → 下降放置的完整流程。"""
if __name__ == "__main__":
    from run_logging import enable_run_logging
    enable_run_logging(__file__)

from workflow import main

if __name__ == "__main__":
    raise SystemExit(main(default_all=True))
