from unittest.mock import Mock, call
import numpy as np
import cv2
import pytest
from loader_app.hardware.usb_camera import USBCamera
from loader_app.core.exceptions import CameraError, ConfigError
from loader_app.pick_uv import image_center
from loader_app.config.settings import USBCameraSettings

def stream_for(monkeypatch, frames):
    stream = Mock()
    stream.isOpened.return_value = True
    stream.getBackendName.return_value = 'DSHOW'
    stream.read.side_effect = [(True, frame) for frame in frames]
    monkeypatch.setattr(cv2, 'VideoCapture', lambda *args: stream)
    return stream

def test_default_usb_mode_is_native_uhd():
    settings = USBCameraSettings()
    camera = USBCamera(settings)
    assert camera._image_size == (3840, 2160)
    assert settings.discard_frames == 12 and settings.best_of_frames == 5
    np.testing.assert_array_equal(image_center(3840,2160), [1920,1080])

def test_best_frame_preserves_original_4k_pixels(monkeypatch):
    import loader_app.hardware.usb_camera as driver
    soft = np.zeros((2160,3840),dtype=np.uint8)
    sharp = np.ones((2160,3840),dtype=np.uint8)
    stream = stream_for(monkeypatch,[soft,sharp])
    monkeypatch.setattr(driver,'_sharpness',lambda frame: float(frame[0,0]))
    with USBCamera(USBCameraSettings(discard_frames=0,best_of_frames=2)) as camera:
        frame=camera.capture(save=False)
        assert frame.image is sharp
        assert (frame.width,frame.height)==(3840,2160)
    assert call(cv2.CAP_PROP_FRAME_WIDTH,3840) in stream.set.call_args_list
    assert call(cv2.CAP_PROP_FRAME_HEIGHT,2160) in stream.set.call_args_list
    stream.release.assert_called_once()

def test_rejects_driver_silent_1080p_fallback(monkeypatch):
    stream_for(monkeypatch,[np.zeros((1080,1920),dtype=np.uint8)])
    with USBCamera(USBCameraSettings(discard_frames=0,best_of_frames=1)) as camera:
        with pytest.raises(CameraError,match='分辨率'):
            camera.capture(save=False)

def test_rejects_wrong_resolution_in_later_candidate(monkeypatch):
    stream_for(monkeypatch,[np.zeros((2160,3840),dtype=np.uint8),np.zeros((1080,1920),dtype=np.uint8)])
    with USBCamera(USBCameraSettings(discard_frames=0,best_of_frames=2)) as camera:
        with pytest.raises(CameraError,match='分辨率'):
            camera.capture(save=False)

def test_real_workflow_rejects_old_resolution():
    with pytest.raises(ConfigError,match='3840'):
        USBCameraSettings().validate((1920,1080),require_4k=True)
    USBCameraSettings().validate((3840,2160),require_4k=True)

def test_invalid_best_frame_count_rejected_before_open(monkeypatch):
    open_stream=Mock()
    monkeypatch.setattr(cv2,'VideoCapture',open_stream)
    with pytest.raises(ConfigError):
        USBCamera(USBCameraSettings(best_of_frames=0)).open()
    open_stream.assert_not_called()
