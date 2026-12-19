import json
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from loader_app.auto_level.config import cli_options
from loader_app.auto_level.features_geometry import MeasurementError
from loader_app.auto_level.focus_learning import FocusSettings, learn_focus
from loader_app.core.exceptions import ConfigError, ServiceError
from loader_app.core.types import CameraKind, Frame, Pose
from loader_app.session import LoaderSession


@pytest.fixture(autouse=True)
def no_focus_viewer(monkeypatch):
    monkeypatch.setattr('parameters.auto_cam_level.FOCUS_LIVE_VIEW', False)


def test_focus_cli_enables_without_overwriting_measured_options(tmp_path):
    path = tmp_path / 'level.json'
    path.write_text('{"focus_learning": {"samples": 5}}', encoding='utf-8')
    assert cli_options(SimpleNamespace(auto_level=True, focus_learning=True, level_config=path)) == {
        'focus_learning': {'samples': 5},
    }
    with pytest.raises(ConfigError, match='--auto-level'):
        cli_options(SimpleNamespace(auto_level=False, focus_learning=True))


@pytest.fixture
def focus_workpoint(tmp_path):
    camera = Mock()
    camera.focus = 455

    def set_focus(value):
        camera.focus = value

    def frame():
        contrast = max(10, 100 - 10*abs(camera.focus-461))
        return (np.indices((48, 80))[1] // 3 % 2 * contrast).astype(np.uint8)

    camera.set_manual_focus.side_effect = set_focus
    camera.focus_samples.side_effect = lambda count: (frame() for _ in range(count))
    camera.capture.side_effect = lambda **kwargs: Frame(frame(), camera=CameraKind.USB, timestamp=1.)
    client = Mock()
    client.count = 2
    centers = np.array([[20., 24.], [55., 24.]])
    payload = {'data': {'holes': [{'ellipse': {'semi_major_axis_px': 6.}}] * 2}}
    client.detect.return_value = centers, None, payload
    pose = Pose(1., 2., 3.)
    robot = SimpleNamespace(get_tcp_pose=lambda: pose)
    context = SimpleNamespace(is_virtual=False, settings=SimpleNamespace(workspace=tmp_path,
        usb_camera=SimpleNamespace(focus=455)), get_camera=Mock(return_value=camera),
        raise_if_cancelled=Mock(), wait=Mock())
    def save_image(image_frame, tag):
        path = tmp_path / f'{tag}-{camera.focus}.png'
        path.write_bytes(cv2.imencode('.png', image_frame.image)[1].tobytes())
        return str(path)

    session = SimpleNamespace(context=context, fingerprint='test-config', data={}, check_pose=Mock(),
                              record=Mock(), save_image=Mock(side_effect=save_image))
    cfg = SimpleNamespace(camera=SimpleNamespace(image_size=(80, 48)), focus_learning=FocusSettings(),
                          control=SimpleNamespace(position_mm=.1, arrival_deg=.03), data={'camera_id': 'usb-test'})
    runtime = SimpleNamespace(session=session, cfg=cfg, check_tool=Mock())
    return runtime, robot, camera, client, pose


def test_focus_refines_and_persists_separate_workpoints(focus_workpoint, tmp_path):
    runtime, robot, camera, client, pose = focus_workpoint
    learn_focus(runtime, robot, 'pick_level', client)
    learn_focus(runtime, robot, 'pick_xy', client)
    directory = tmp_path / 'focus_learning' / 'test-config'
    assert runtime.session.data['focus_workpoints'] == {'pick_level': 461, 'pick_xy': 461}
    assert camera.focus == 461
    assert json.loads((directory / 'pick_level.json').read_text())['focus'] == 461

    runtime.session.data = {}
    learn_focus(runtime, robot, 'pick_xy', client)
    assert json.loads((directory / 'pick_xy.json').read_text())['cached_focus'] == 461
    pose.z += 1.
    learn_focus(runtime, robot, 'pick_xy', client)
    assert json.loads((directory / 'pick_xy.json').read_text())['cached_focus'] is None


def test_focus_rejects_image_geometry_changes_and_aborts_on_robot_motion(focus_workpoint, tmp_path):
    runtime, robot, camera, client, _ = focus_workpoint
    centers, _, payload = client.detect.return_value
    client.detect.side_effect = lambda image: (centers + (2. if camera.focus != 455 else 0.), None, payload)
    learn_focus(runtime, robot, 'place_xy', client)
    path = tmp_path / 'focus_learning' / 'test-config' / 'place_xy.json'
    saved = path.read_bytes()
    assert json.loads(saved)['focus'] == 455
    assert json.loads(saved)['rejected']

    runtime.session.check_pose.side_effect = ServiceError('robot moved')
    with pytest.raises(ServiceError, match='robot moved'):
        learn_focus(runtime, robot, 'place_xy', client)
    assert path.read_bytes() == saved
    assert camera.focus == 455


def test_resumed_session_reapplies_locked_focus_for_the_stage():
    session = LoaderSession.__new__(LoaderSession)
    session.data = {'focus_workpoints': {'pick_level': 450, 'pick_xy': 461, 'place_xy': 447}}
    session.context = SimpleNamespace(wait=Mock())
    session.level_config = SimpleNamespace(focus_learning=FocusSettings())
    camera = Mock()
    camera.set_manual_focus.side_effect = [True, False]
    session._apply_workpoint_focus(camera, 'place')
    session._apply_workpoint_focus(camera, 'place')
    assert [call.args for call in camera.set_manual_focus.call_args_list] == [(447,), (447,)]
    session.context.wait.assert_called_once_with(.2)


def only_detect_focused_ring(client, camera):
    visible = client.detect.return_value

    def detect(image):
        if camera.focus != 461:
            raise MeasurementError('image too blurred')
        return visible

    client.detect.side_effect = detect


def test_blurred_anchor_recovers_ring_and_saves_candidate_photo_before_servo(focus_workpoint, tmp_path):
    runtime, robot, camera, client, _ = focus_workpoint
    only_detect_focused_ring(client, camera)
    with pytest.raises(ServiceError, match='已找到清晰档位 461'):
        learn_focus(runtime, robot, 'pick_level', client)
    directory = tmp_path / 'focus_learning' / 'test-config'
    result = json.loads((directory / 'pick_level.candidate.json').read_bytes())
    assert result['focus'] == 461 and result['geometry_verified'] is False
    assert result['reference_points'] is None
    assert result['coarse_scores'] and max(result['coarse_scores'], key=result['coarse_scores'].get) == '461'
    assert cv2.imread(result['image'], cv2.IMREAD_GRAYSCALE).max() == 100
    assert not (directory / 'pick_level.json').exists()
    assert runtime.session.data == {} and camera.focus == 455
    assert runtime.session.record.call_args.args[0] == 'focus_reference_required'


def test_blurred_anchor_uses_history_first_and_original_trusted_points(focus_workpoint, tmp_path):
    runtime, robot, camera, client, pose = focus_workpoint
    centers, _, payload = client.detect.return_value
    client.detect.side_effect = lambda image: (centers + (.4 if camera.focus != 455 else 0.), None, payload)
    learn_focus(runtime, robot, 'pick_xy', client)
    path = tmp_path / 'focus_learning' / 'test-config' / 'pick_xy.json'
    original = json.loads(path.read_bytes())
    calls = []

    def detect(image):
        calls.append(camera.focus)
        if camera.focus == 455:
            raise MeasurementError('image too blurred')
        return centers + .4, None, payload

    pose.z += .02
    client.detect.side_effect = detect
    learn_focus(runtime, robot, 'pick_xy', client)
    result = json.loads(path.read_bytes())
    assert calls[:2] == [461, 455]
    assert result['geometry_verified'] is True and result['reference_source'] == 'saved'
    assert result['reference_points'] == original['reference_points']
    assert result['reference_pose'] == original['reference_pose']
    assert result['coarse_scores'] == {} and result['focus'] == 461


@pytest.mark.parametrize('change', ['legacy', 'camera', 'fingerprint', 'workpoint', 'reference_pose', 'geometry', 'shape'])
def test_untrusted_or_old_history_cannot_approve_recovered_geometry(focus_workpoint, tmp_path, change):
    runtime, robot, camera, client, _ = focus_workpoint
    learn_focus(runtime, robot, 'pick_xy', client)
    path = tmp_path / 'focus_learning' / 'test-config' / 'pick_xy.json'
    record = json.loads(path.read_bytes())
    if change == 'legacy':
        record = {key: record[key] for key in ('focus', 'pose')} | {'version': 1}
    if change == 'camera': record['camera_id'] = 'other-camera'
    if change == 'fingerprint': record['fingerprint'] = 'other-configuration'
    if change == 'workpoint': record['workpoint'] = 'place_xy'
    if change == 'reference_pose': record['reference_pose'][2] += .2
    if change == 'geometry': record['geometry_verified'] = False
    if change == 'shape': record['reference_points'].pop()
    path.write_text(json.dumps(record), encoding='utf-8')
    original = path.read_bytes()
    runtime.session.data = {}
    only_detect_focused_ring(client, camera)
    with pytest.raises(ServiceError, match='可信孔心参考'):
        learn_focus(runtime, robot, 'pick_xy', client)
    assert path.read_bytes() == original
    assert runtime.session.data == {} and camera.focus == 455


def test_saved_geometry_rejects_shifted_ring_after_anchor_becomes_blurred(focus_workpoint, tmp_path):
    runtime, robot, camera, client, _ = focus_workpoint
    learn_focus(runtime, robot, 'place_xy', client)
    path = tmp_path / 'focus_learning' / 'test-config' / 'place_xy.json'
    original = path.read_bytes()
    centers, _, payload = client.detect.return_value

    def detect(image):
        if camera.focus == 455:
            raise MeasurementError('image too blurred')
        return centers + 2., None, payload

    client.detect.side_effect = detect
    with pytest.raises(ServiceError, match='未取得可用完整孔环'):
        learn_focus(runtime, robot, 'place_xy', client)
    assert path.read_bytes() == original and camera.focus == 455


def test_coarse_scan_uses_workpoint_roi_and_ignores_background_peak(focus_workpoint, tmp_path):
    runtime, robot, camera, client, _ = focus_workpoint
    runtime.cfg.focus_learning = FocusSettings(coarse_rois={'pick_level': [40, 0, 40, 48]})
    def image():
        pattern = np.indices((48, 80))[1] // 3 % 2
        image = pattern * max(10, 100 - 10*abs(camera.focus-461))
        image[:, :40] = pattern[:, :40] * max(10, 240 - 15*abs(camera.focus-439))
        return image.astype(np.uint8)
    camera.focus_samples.side_effect = lambda count: (image() for _ in range(count))
    camera.capture.side_effect = lambda **kwargs: Frame(image(), camera=CameraKind.USB, timestamp=1.)
    only_detect_focused_ring(client, camera)
    with pytest.raises(ServiceError, match='可信孔心参考'):
        learn_focus(runtime, robot, 'pick_level', client)
    path = tmp_path / 'focus_learning' / 'test-config' / 'pick_level.candidate.json'
    result = json.loads(path.read_bytes())
    assert result['focus'] == 461 and result['coarse_roi'] == [40, 0, 40, 48]
    assert max(result['coarse_scores'], key=result['coarse_scores'].get) == '461'


@pytest.mark.parametrize('rois', [[], {'wrong': [0, 0, 8, 8]}, {'pick_xy': [75, 0, 8, 8]},
                                {'pick_xy': [-1, 0, 8, 8]}, {'pick_xy': [0, 0, 8.5, 8]}])
def test_invalid_coarse_roi_fails_before_camera_access(rois):
    with pytest.raises(ValueError, match='ROI|观察位'):
        FocusSettings(coarse_rois=rois).validate((80, 48))


def test_missing_reference_stops_level_workflow_before_motion_or_jacobian_learning(focus_workpoint):
    from loader_app.auto_level.runtime import LevelRuntime, ensure_levelled
    runtime, robot, camera, client, pose = focus_workpoint
    only_detect_focused_ring(client, camera)
    session = runtime.session
    session.data.update(phase='pick_position', holding=False, blocked=False, pose=pose.as_list())
    session.level_config = runtime.cfg
    session.level_runtime = runtime
    session.robot = Mock(return_value=robot)
    session.save = Mock()
    session.cancel = Mock()
    runtime.client = client
    runtime.move = Mock()
    runtime.calibrate_xy = Mock()
    runtime.run = lambda: LevelRuntime.run(runtime)
    with pytest.raises(ServiceError, match='可信孔心参考'):
        ensure_levelled(session)
    assert session.data['blocked'] and session.data['active_step'] == 'auto_level'
    session.cancel.assert_called_once()
    runtime.move.assert_not_called()
    runtime.calibrate_xy.assert_not_called()


def test_final_frame_is_verified_before_committing_new_focus(focus_workpoint, tmp_path):
    runtime, robot, camera, client, _ = focus_workpoint
    centers, _, payload = client.detect.return_value
    observations = []
    def detect(image):
        observations.append(camera.focus)
        # The fresh final frame is the second detection at the selected focus.
        shift = 2. if observations.count(461) == 2 else 0.
        return centers + shift, None, payload
    client.detect.side_effect = detect
    with pytest.raises(ServiceError, match='最终对焦照片'):
        learn_focus(runtime, robot, 'pick_xy', client)
    assert not (tmp_path / 'focus_learning').exists()
    assert runtime.session.data == {} and camera.focus == 455


def test_focus_learning_publishes_detection_scoring_and_final_frames(focus_workpoint, monkeypatch):
    monkeypatch.setattr('parameters.auto_cam_level.FOCUS_LIVE_VIEW', True)
    runtime, robot, camera, client, _ = focus_workpoint
    preview = Mock()
    monkeypatch.setattr('loader_app.auto_level.focus_learning.FocusPreview', Mock(return_value=preview))
    only_detect_focused_ring(client, camera)
    with pytest.raises(ServiceError, match='可信孔心参考'):
        learn_focus(runtime, robot, 'pick_level', client)
    phases = [event.args[1] for event in preview.update.call_args_list]
    assert 'Detecting ring' in phases and 'Ring unavailable' in phases
    assert 'Coarse search' in phases and 'Hole edge search' in phases
    assert 'Verifying final focus' in phases and 'Reference required' in phases
    sample = next(event for event in preview.update.call_args_list if event.args[1] == 'Coarse search')
    assert sample.kwargs['regions'] and sample.kwargs['score'] > 0
    preview.stopped.assert_called_once()
