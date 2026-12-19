"""第二阶段实时查看窗口：独立进程读取控制器写出的最新标注帧并显示。

控制器（loader_app）保持纯命令行、不创建 OpenCV 窗口；需要实时画面时，
由本脚本单独启动一个小窗口。关闭窗口或按 q/Esc 即退出，不影响伺服。
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2


def main() -> int:
    parser = argparse.ArgumentParser(description="查看第二阶段实时伺服标注画面")
    parser.add_argument("--path", type=Path, required=True, help="控制器持续写入的 JPEG 路径")
    parser.add_argument("--window", default="Stage 2 live view")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--idle-timeout-s", type=float, default=0.0,
                        help="超过该秒数没有新帧则退出；0 表示一直等待")
    args = parser.parse_args()

    cv2.namedWindow(args.window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(args.window, args.width, args.height)
    last_stamp = None
    last_update = time.monotonic()
    while True:
        try:
            stamp = args.path.stat().st_mtime_ns
        except OSError:
            stamp = None
        if stamp is not None and stamp != last_stamp:
            image = cv2.imread(str(args.path))
            if image is not None:
                cv2.imshow(args.window, image)
                last_stamp = stamp
                last_update = time.monotonic()
        try:
            key = cv2.waitKey(50) & 0xFF
            visible = cv2.getWindowProperty(args.window, cv2.WND_PROP_VISIBLE)
        except Exception:
            break
        if key in (27, ord("q")) or visible < 1:
            break
        if args.idle_timeout_s > 0 and time.monotonic() - last_update > args.idle_timeout_s:
            break
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
