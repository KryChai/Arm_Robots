from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

from loader_app.auto_level.focus_preview import FocusPreview
from loader_app.servo import ServoHelpers


def test_focus_preview_draws_regions_and_points_on_a_copy():
    session = SimpleNamespace(_show_live=Mock(return_value=True))
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    preview = FocusPreview(session, 'pick_level', enabled=True)
    preview.update(image, 'Coarse search', 455, regions=(np.s_[50:200, 100:300],),
                   score=1234.5, best=461, points=[[200., 100.]])
    rendered = session._show_live.call_args.args[0]
    assert rendered.shape == (562, 640, 3)
    assert rendered[132, 150, 1] > 150 and rendered[132, 150, 2] > 150
    assert rendered[182, 200, 1] > 150
    assert not image.any()
    session._show_live.assert_called_once()
    assert session._show_live.call_args.kwargs == {'window': 'Autofocus live view'}


def test_closed_focus_viewer_disables_later_display_updates():
    session = SimpleNamespace(_show_live=Mock(return_value=False))
    preview = FocusPreview(session, 'pick_xy', enabled=True)
    image = np.zeros((240, 320), dtype=np.uint8)
    preview.update(image, 'Detecting ring', 455)
    preview.update(image, 'Hole edge search', 461)
    preview.stopped()
    session._show_live.assert_called_once()
    assert not preview.enabled


def test_viewer_process_is_reused_and_user_close_is_respected(tmp_path, monkeypatch):
    import subprocess
    process = Mock()
    process.poll.return_value = None
    launch = Mock(return_value=process)
    monkeypatch.setattr(subprocess, 'Popen', launch)
    session = SimpleNamespace(report_dir=tmp_path, context=SimpleNamespace(log=Mock()))
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    assert ServoHelpers._show_live(session, image, window='Autofocus live view')
    assert ServoHelpers._show_live(session, image, window='Autofocus live view')
    launch.assert_called_once()
    assert launch.call_args.args[0][-2:] == ['--window', 'Autofocus live view']
    assert cv2.imread(str(tmp_path / 'live_view.jpg')).shape == image.shape
    process.poll.return_value = 0
    assert not ServoHelpers._show_live(session, image)
    launch.assert_called_once()


def test_live_view_exits_when_window_close_button_is_used(tmp_path, monkeypatch):
    import sys
    from tools import live_view
    monkeypatch.setattr(sys, 'argv', ['live_view.py', '--path', str(tmp_path / 'frame.jpg')])
    for name in ('namedWindow', 'resizeWindow', 'destroyAllWindows'):
        monkeypatch.setattr(cv2, name, Mock())
    wait = Mock(return_value=-1)
    monkeypatch.setattr(cv2, 'waitKey', wait)
    monkeypatch.setattr(cv2, 'getWindowProperty', Mock(return_value=0))
    assert live_view.main() == 0
    wait.assert_called_once_with(50)
    cv2.destroyAllWindows.assert_called_once()
