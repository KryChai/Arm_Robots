"""盖板工作流的第一阶段视觉伺服磁吸取件入口。"""

if __name__ == "__main__":
    from run_logging import enable_run_logging
    enable_run_logging(__file__)

from loader_app.pick_workflow import main, run_pick_phase, save_uv_reference


if __name__ == "__main__":
    raise SystemExit(main())
