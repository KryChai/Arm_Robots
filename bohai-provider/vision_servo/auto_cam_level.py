"""自动调平入口；默认只调平/辨识，--pick 继续磁吸取件。"""
import sys
from loader_app.pick_workflow import main
from run_logging import enable_run_logging


def run(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    pick = '--pick' in args
    if pick:
        args.remove('--pick')
    if '--auto-level' not in args:
        args.append('--auto-level')
    if not pick and '--level-only' not in args:
        args.append('--level-only')
    return main(args)


if __name__ == '__main__':
    enable_run_logging(__file__)
    raise SystemExit(run())
