"""控制器测试不弹曲线窗口或启动异步出图；导出另有真实文件测试。"""
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from loader_app.telemetry import RunTelemetry


@pytest.fixture(autouse=True)
def no_plot_processes(monkeypatch):
    monkeypatch.setattr(RunTelemetry,"launch_plotter",lambda *args,**kwargs: None)


@pytest.fixture
def usb_video_input(monkeypatch):
    stream = Mock()
    stream.isOpened.return_value = True
    stream.getBackendName.return_value = "DSHOW"
    stream.set.return_value = False
    stream.read.return_value = (True, np.zeros((24, 32, 3), dtype=np.uint8))
    open_stream = Mock(return_value=stream)
    monkeypatch.setattr(cv2, "VideoCapture", open_stream)
    return open_stream, stream
