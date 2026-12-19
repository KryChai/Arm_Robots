"""独立的 USB 相机对焦扫描工具。

不依赖机械臂、检测服务和会话：只打开 USB 相机，围绕标定档位逐档设置手动
焦距，用与 focus_learning 相同的 Tenengrad 指标（Sobel 梯度能量均值）统计
清晰度，输出每档分数、最佳档位和对应原图，便于现场单独验证镜头、驱动、
光照和 ROI，不影响生产会话与对焦学习结果。

示例：
    python tools/focus_probe.py --settings workspace/parameters/devices.json
    python tools/focus_probe.py --anchor 461 --radius 8 --step 2 --roi 960,540,1920,1080
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# tools/ 不是包目录，直接运行时把应用根目录加入导入路径。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loader_app.auto_level.focus_learning import _sharpness  # 与生产选档一致的清晰度指标
from loader_app.config.settings import AppSettings, USBCameraSettings
from loader_app.core.exceptions import CameraError, ConfigError
from loader_app.hardware.usb_camera import USBCamera
from parameters import common as c
from parameters.auto_cam_level import FOCUS_LEARNING


def _workspace() -> Path:
    path = Path(c.WORKSPACE_DIR)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _camera_settings(args) -> tuple[USBCameraSettings, Path]:
    if args.settings is not None:
        app = AppSettings.load(args.settings)
        settings, workspace = app.usb_camera, app.workspace
    else:
        settings = USBCameraSettings(
            device_index=c.CAMERA_INDEX, backend=c.CAMERA_BACKEND, fourcc=c.CAMERA_FOURCC,
            discard_frames=c.CAMERA_DISCARD_FRAMES, best_of_frames=c.CAMERA_BEST_OF_FRAMES,
            focus=c.CAMERA_FOCUS)
        workspace = _workspace()
    for name in ('device_index', 'backend', 'fourcc'):
        value = getattr(args, name, None)
        if value is not None:
            setattr(settings, name, value)
    return settings, workspace


def _focus_values(anchor: int, radius: int, step: int) -> list[int]:
    offsets = set(range(-radius, radius + 1, step)) | {0}
    return sorted(value for value in (anchor + offset for offset in offsets) if 0 <= value <= 1023)


def _region(roi, size):
    width, height = size
    if roi is None:
        return np.s_[0:height, 0:width]
    x, y, w, h = roi
    if x < 0 or y < 0 or w < 8 or h < 8 or x + w > width or y + h > height:
        raise ValueError(f'ROI {list(roi)} 超出图像范围或小于 8×8')
    return np.s_[y:y+h, x:x+w]


class Preview:
    """可选实时窗口；headless 环境自动降级为纯命令行。"""

    def __init__(self, enabled: bool, roi):
        self.enabled = enabled
        self.roi = roi
        self.stopped = False
        self.available = enabled
        if enabled:
            try:
                cv2.namedWindow('Focus probe', cv2.WINDOW_NORMAL)
                cv2.resizeWindow('Focus probe', 1024, 576)
            except cv2.error:
                self.available = self.enabled = False

    def update(self, image, focus: int, score: float, best):
        if not self.enabled:
            return
        height, width = image.shape[:2]
        scale = min(1., 1280 / width, 720 / height)
        view = cv2.resize(image, (round(width*scale), round(height*scale)), interpolation=cv2.INTER_AREA)
        if self.roi is not None:
            x, y, w, h = self.roi
            cv2.rectangle(view, (round(x*scale), round(y*scale)),
                          (round((x+w)*scale), round((y+h)*scale)), (0, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(view, f'Focus {focus} | Tenengrad {score:.2f} | Best {best}', (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (240, 240, 240), 2, cv2.LINE_AA)
        cv2.putText(view, 'q / Esc: stop', (12, 56), cv2.FONT_HERSHEY_SIMPLEX, .5,
                    (200, 200, 200), 1, cv2.LINE_AA)
        try:
            cv2.imshow('Focus probe', view)
            if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                self.stopped = True
        except cv2.error:
            self.enabled = False
            self.available = False

    def close(self):
        if self.available:
            try:
                cv2.destroyWindow('Focus probe')
                cv2.waitKey(1)
            except cv2.error:
                pass


def scan(camera, values, region, samples, settle_s, preview, image_dir, save_images):
    rows = []
    best_focus, best_score = None, float('-inf')
    for index, focus in enumerate(values, 1):
        if preview.stopped:
            break
        camera.set_manual_focus(focus)
        time.sleep(settle_s)
        scores, best_image, best_sample = [], None, float('-inf')
        for image in camera.focus_samples(samples):
            score = _sharpness(image, (region,))
            scores.append(score)
            if score > best_sample:
                best_image, best_sample = image, score
        median = float(np.median(scores))
        if median > best_score:
            best_focus, best_score = focus, median
        image_path = ''
        if save_images and best_image is not None:
            image_path = image_dir / f'focus_{focus:04d}.jpg'
            cv2.imwrite(str(image_path), best_image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append(dict(focus=focus, median=median, minimum=float(min(scores)),
                         maximum=float(max(scores)), samples=[float(v) for v in scores], image=str(image_path)))
        print(f'[{index}/{len(values)}] focus={focus:<4} Tenengrad={median:9.2f} '
              f'(min {min(scores):.2f}, max {max(scores):.2f}) best={best_focus}')
        if best_image is not None:
            preview.update(best_image, focus, median, best_focus)
    return rows, best_focus, best_score


def write_report(directory, rows, args, anchor, settings, image_size, best_focus, best_score, interrupted):
    report = dict(anchor=anchor, radius=args.radius, step=args.step, samples=args.samples,
                  settle_s=args.settle, roi=list(args.roi) if args.roi else None,
                  image_size=list(image_size), device_index=settings.device_index,
                  backend=settings.backend,
                  best_focus=best_focus, best_score=best_score, interrupted=interrupted, values=rows)
    with open(directory / 'focus_sweep.json', 'w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    with open(directory / 'focus_sweep.csv', 'w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(('focus', 'tenengrad_median', 'tenengrad_min', 'tenengrad_max', 'image'))
        for row in rows:
            writer.writerow((row['focus'], row['median'], row['minimum'], row['maximum'], row['image']))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='独立 USB 相机对焦档位扫描（不使用机械臂和检测服务）')
    parser.add_argument('--settings', type=Path, help='devices.json 快照；省略时使用 parameters/common.py 的相机宏')
    parser.add_argument('--device-index', type=int)
    parser.add_argument('--backend', choices=('auto', 'dshow', 'msmf', 'v4l2'))
    parser.add_argument('--fourcc')
    parser.add_argument('--anchor', type=int, help='扫描中心档位；省略时取相机配置的 focus')
    parser.add_argument('--radius', type=int, default=FOCUS_LEARNING['search_radius'], help='中心两侧各搜索的档位数')
    parser.add_argument('--step', type=int, default=4, help='档位步长；粗定峰值后可缩小半径和步长再细扫')
    parser.add_argument('--samples', type=int, default=FOCUS_LEARNING['samples'], help='每档采样帧数，取中位数')
    parser.add_argument('--settle', type=float, default=FOCUS_LEARNING['settle_s'], help='每档切换后的稳定等待秒数')
    parser.add_argument('--roi', type=lambda text: tuple(int(v) for v in text.split(',')),
                        help='评分区域 x,y,宽,高；省略时使用整幅图像')
    parser.add_argument('--width', type=int, default=c.IMAGE_WIDTH)
    parser.add_argument('--height', type=int, default=c.IMAGE_HEIGHT)
    parser.add_argument('--out', type=Path, help='输出目录；省略时写入 WORKSPACE_DIR/focus_probe/<时间戳>')
    parser.add_argument('--no-images', action='store_true', help='只统计分数，不保存每档 JPEG')
    parser.add_argument('--no-preview', action='store_true', help='不打开实时窗口')
    args = parser.parse_args(argv)

    if args.radius < 1 or args.step < 1 or args.samples < 1 or args.settle < 0:
        parser.error('radius/step/samples 必须为正整数，settle 必须非负')
    if args.roi is not None and len(args.roi) != 4:
        parser.error('--roi 必须是 x,y,宽,高 四个整数')

    try:
        settings, workspace = _camera_settings(args)
        anchor = args.anchor if args.anchor is not None else settings.focus
        if not 0 <= anchor <= 1023:
            parser.error('缺少有效锚点：请设置 CAMERA_FOCUS 或用 --anchor 指定 0~1023 的档位')
        image_size = (args.width, args.height)
        region = _region(args.roi, image_size)
        values = _focus_values(anchor, args.radius, args.step)
        directory = args.out or workspace / 'focus_probe' / datetime.now().strftime('%Y%m%d_%H%M%S')
        directory.mkdir(parents=True, exist_ok=True)
    except (ConfigError, ValueError) as exc:
        print(f'配置错误: {exc}', file=sys.stderr)
        return 2

    print(f'相机: 序号 {settings.device_index}，后端 {settings.backend}，{image_size[0]}×{image_size[1]}')
    print(f'锚点 {anchor}，范围 ±{args.radius}，步长 {args.step}，共 {len(values)} 档：{values}')
    print(f'每档 {args.samples} 帧，稳定等待 {args.settle}s，输出 {directory}')

    preview = Preview(not args.no_preview, args.roi)
    try:
        with USBCamera(settings, image_size=image_size) as camera:
            try:
                rows, best_focus, best_score = scan(
                    camera, values, region, args.samples, args.settle, preview, directory, not args.no_images)
            finally:
                try:
                    camera.set_manual_focus(anchor)
                    print(f'已恢复锚点档位 {anchor}')
                except CameraError as exc:
                    print(f'恢复锚点档位 {anchor} 失败: {exc}', file=sys.stderr)
    except (CameraError, ConfigError) as exc:
        print(f'相机错误: {exc}', file=sys.stderr)
        return 3
    finally:
        preview.close()

    write_report(directory, rows, args, anchor, settings, image_size, best_focus, best_score, preview.stopped)
    print(f'\n最佳档位 {best_focus}，Tenengrad {best_score:.2f}；报告 {directory / "focus_sweep.json"}')
    if len(rows) > 1:
        ranked = sorted(rows, key=lambda row: row['median'], reverse=True)[:3]
        print('前三档: ' + '，'.join(f'{row["focus"]}({row["median"]:.2f})' for row in ranked))
    return 130 if preview.stopped else 0


if __name__ == '__main__':
    raise SystemExit(main())
