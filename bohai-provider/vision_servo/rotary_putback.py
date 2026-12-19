"""回转工件工作流第一阶段取件后的原地放回入口。

先运行 rotary_magnet_pick.py 得到 session.json，再执行本脚本把工件放回原位
置、释放磁吸并回升到取件抬升位。参数快照沿用回转工件取件入口，保证会话指纹一致。
"""

if __name__ == "__main__":
    from run_logging import enable_run_logging
    enable_run_logging(__file__)

from loader_app.putback import main, plan_put_back, put_back
from rotary_magnet_pick import rotary_paths


def rotary_main(argv=None):
    return main(argv, configuration_paths=rotary_paths)


if __name__ == "__main__":
    raise SystemExit(rotary_main())
