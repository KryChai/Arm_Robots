"""USB 驱动测试用模拟的视频输入，覆盖设备打开、取帧和配置迁移。"""
from unittest.mock import call

import cv2
import pytest

from loader_app.config.settings import AppSettings, USBCameraSettings
from loader_app.core.exceptions import CameraError, ConfigError
from loader_app.core.types import CameraKind
from loader_app.hardware.usb_camera import USBCamera


@pytest.mark.parametrize(("backend", "active_backend", "api"), [
    ("auto", "DSHOW", cv2.CAP_ANY),
    ("v4l2", "V4L2", cv2.CAP_V4L2),
])
def test_usb_camera_requests_device_mode_and_discards_buffered_frames(
    usb_video_input, backend, active_backend, api,
):
    open_stream, stream = usb_video_input
    stream.getBackendName.return_value = active_backend
    image = stream.read.return_value[1]
    stream.read.side_effect = [(True, image + 1), (True, image + 2), (True, image)]
    settings = USBCameraSettings(device_index=2, backend=backend, fourcc="MJPG", discard_frames=2, best_of_frames=1)
    with USBCamera(settings, image_size=(32, 24)) as camera:
        frame = camera.capture(save=False)
        open_stream.assert_called_once_with(2, api)
        size_requests = [call.set(cv2.CAP_PROP_FRAME_WIDTH, 32), call.set(cv2.CAP_PROP_FRAME_HEIGHT, 24)]
        codec_request = [call.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))]
        mode_requests = size_requests + codec_request if active_backend == "DSHOW" else codec_request + size_requests
        assert stream.method_calls == [
            call.isOpened(),
            call.getBackendName(),
            *mode_requests,
            call.read(),
            call.read(),
            call.read(),
        ]
        assert frame.camera is CameraKind.USB
        assert frame.image is image
    stream.release.assert_called_once_with()


def test_usb_camera_releases_failed_open(usb_video_input):
    _, stream = usb_video_input
    stream.isOpened.return_value = False
    camera = USBCamera(USBCameraSettings())
    with pytest.raises(CameraError, match="无法打开"):
        camera.open()
    assert not camera.is_opened
    stream.release.assert_called_once_with()


def test_usb_camera_reports_failed_read(usb_video_input):
    _, stream = usb_video_input
    stream.read.return_value = (False, None)
    with USBCamera(USBCameraSettings()) as camera:
        with pytest.raises(CameraError, match="未读到有效图像"):
            camera.capture(save=False)
    stream.release.assert_called_once_with()


def test_manual_focus_is_read_back_and_reissued_after_reopening(usb_video_input):
    _, stream = usb_video_input
    stream.set.return_value = True
    stream.get.return_value = 461
    camera = USBCamera(USBCameraSettings(), image_size=(32, 24))
    assert camera.set_manual_focus(461)
    assert not camera.set_manual_focus(461)
    camera.close()
    assert camera.set_manual_focus(461)
    stream.get.return_value = 461
    with pytest.raises(CameraError, match='未确认手动对焦档位 463'):
        camera.set_manual_focus(463)
    assert stream.get.call_args_list == [call(cv2.CAP_PROP_FOCUS)] * 3
    camera.close()


@pytest.mark.parametrize("options", [
    {"device_index": -1},
    {"backend": "unknown"},
    {"fourcc": "MJPEG"},
    {"discard_frames": -1},
])
def test_invalid_usb_configuration_is_rejected_before_open(options, usb_video_input):
    open_stream, _ = usb_video_input
    camera = USBCamera(USBCameraSettings(**options))
    with pytest.raises(ConfigError, match="USB 相机"):
        camera.open()
    open_stream.assert_not_called()


def test_legacy_settings_require_explicit_usb_configuration_in_real_mode(tmp_path):
    settings = tmp_path / "devices.json"
    settings.write_text('{"mode": "virtual", "industrial_camera": {"device_index": 3}}', encoding="utf-8")
    with pytest.raises(ConfigError, match="usb_camera"):
        AppSettings.load(settings, mode="real")
    assert AppSettings.load(settings).usb_camera == USBCameraSettings()
