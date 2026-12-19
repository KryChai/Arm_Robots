"""回转工件视觉伺服磁吸取件。XYZ 为 mm，RX/RY/RZ 为 SDK 轴角分量，单位 deg。"""

from loader_app.pick_workflow import main as run_pick_workflow
from parameters import rotary_pick
from parameters.build import default_paths, profile
from run_logging import enable_run_logging


def rotary_profile(mode, points):
    config = profile(mode, points, pick_parameters=rotary_pick, expected_holes=rotary_pick.EXPECTED_HOLES)
    config["pieces"][0]["name"] = "回转工件"
    config["pieces"][0]["base_model"] = "base_hole_circle_fit"
    config["pieces"][0]["place_descent_waypoint_xyz"] = rotary_pick.PLACE_DESCENT_WAYPOINT_XYZ
    return config


def rotary_paths(mode, points, position_preset=None):
    if position_preset is not None:
        raise ValueError("回转工件入口不支持 --test/--provider 盖板位置预设")
    return default_paths(mode, points, profile_builder=rotary_profile, profile_prefix="rotary-")


def main(argv=None):
    return run_pick_workflow(argv, configuration_paths=rotary_paths, default_piece="回转工件",
                             real_lift_z_mm=rotary_pick.PICK_LIFT_Z_MM)


if __name__ == "__main__":
    enable_run_logging(__file__)
    raise SystemExit(main())
