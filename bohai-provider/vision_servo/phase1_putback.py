"""盖板工作流第一阶段取件后的原地放回入口。

先运行 phase1_pick_uv.py 得到 session.json，再执行本脚本把工件放回原位置、
释放磁吸并回升到取件抬升位。
"""

if __name__ == "__main__":
    from run_logging import enable_run_logging
    enable_run_logging(__file__)

from loader_app.putback import main, plan_put_back, put_back


if __name__ == "__main__":
    raise SystemExit(main())
