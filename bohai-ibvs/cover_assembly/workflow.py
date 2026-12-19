"""盖板工件整圈锁付入口，使用 Hole7。"""

from pathlib import Path
import sys
from urllib.parse import urlsplit

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import robot_esd_pick_assembly_task as assembly
from cover_assembly import waypoints
from yolo_service_api import usb_hole_endpoint


YOLO_API_URL = "http://127.0.0.1:8001/api/usb_hole7_detect"

def add_task_arguments(parser):
    assembly.add_task_arguments(parser)
    parser.description = "盖板工件整圈锁付（Hole7）"
    parser.set_defaults(yolo_api_url=YOLO_API_URL)


def configure_task(args):
    try:
        detection_url = usb_hole_endpoint(args.yolo_api_url, "detect")
        if urlsplit(detection_url).path != "/api/usb_hole7_detect":
            raise ValueError("--yolo-api-url 必须指向 /api/usb_hole7_detect")
        if args.circle_refine_url is not None:
            assembly.ibvs.refinement_url(detection_url, args.circle_refine_url)
    except ValueError as error:
        raise SystemExit(f"盖板锁付配置错误：{error}") from error
    assembly.configure_task(args)


def main(argv=None):
    ibvs = assembly.ibvs
    previous_settings = {
        name: getattr(ibvs, name)
        for name in ("YOLO_API_URL", "CIRCLE_REFINE_URL", "FINE_ENABLED",
                     "CIRCLE_PLOTS_ENABLED", "FINE_SETTINGS", "SERVO_MODE")
    }
    previous_hole_count = assembly.RUN_HOLE_COUNT
    try:
        return assembly.run_cli(
            argv,
            entrypoint="robot_esd_pick_assembly_cover_task",
            task_options={
                "photo_joint_angles": waypoints.PHOTO_JOINT_ANGLES,
                "intermediate_joint_angles": waypoints.INTERMEDIATE_JOINT_ANGLES,
                "approach_pickup_joint_angles": waypoints.APPROACH_PICKUP_JOINT_ANGLES,
                "pickup_joint_angles": waypoints.PICKUP_JOINT_ANGLES,
                "finish_joint_angles": waypoints.FINISH_JOINT_ANGLES,
                "assembly_offset": waypoints.ASSEMBLY_OFFSET_MM,
            },
            add_arguments=add_task_arguments,
            configure_run=configure_task,
        )
    finally:
        for name, value in previous_settings.items():
            setattr(ibvs, name, value)
        assembly.RUN_HOLE_COUNT = previous_hole_count


if __name__ == "__main__":
    from run_logging import enable_run_logging

    enable_run_logging(__file__)
    raise SystemExit(main())
