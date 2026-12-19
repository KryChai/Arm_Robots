"""Exercise physical rotations, perception rejection and the persistent pickup handoff."""
import json
import time

import cv2
import numpy as np
import pytest

from loader_app.auto_level.config import LevelConfig
from loader_app.auto_level.control import Observation, RotationServo
from loader_app.auto_level.ellipse_client import parse_ellipses
from loader_app.auto_level.features_geometry import CameraModel, MeasurementError, normal_error
from loader_app.auto_level.rotations import RotationSpace, angular_distance, rotation_matrix
from loader_app.auto_level.runtime import approach_pose
from loader_app.core.exceptions import ConfigError, ServiceError
from loader_app.core.types import Pose
from loader_app.pick_workflow import run_pick_phase
from loader_app.session import LoaderSession, write_json
from parameters.build import profile, settings


def session_for(tmp_path, options=None, points=6, calibrated_camera=False):
    config = profile('virtual', points)
    if calibrated_camera:
        for stage in ('pick_calibration', 'place_calibration'):
            cal = config['pieces'][0][stage]
            cal['intrinsics'] = [900., 0., 400., 0., 700., 300., 0., 0., 1.]
            cal['distortion'] = [-.08, .01, .001, -.001, 0.]
    device = settings()
    device['workspace_dir'] = str(tmp_path/'workspace')
    write_json(tmp_path/'profile.json', config)
    write_json(tmp_path/'devices.json', device)
    return LoaderSession(tmp_path/'profile.json', tmp_path/'devices.json', tmp_path/'session.json',
                         mode='virtual', auto_level={} if options is None else options)


def test_physical_rotations_near_pi_have_two_independent_tilt_directions():
    origin = [100., 20., 500., 126.96, 127.01, .59]
    space = RotationSpace(origin)
    responses = []
    for axis in range(2):
        action = np.zeros(2); action[axis] = .1
        target = space.apply(origin, action)
        np.testing.assert_allclose(target[:3], origin[:3])
        np.testing.assert_allclose(space.delta(origin, target), [*action, 0.], atol=1e-7)
        responses.append((rotation_matrix(target)[:, 2]-rotation_matrix(origin)[:, 2])/.1)
    singular = np.linalg.svd(np.column_stack(responses), compute_uv=False)
    assert singular[0]/singular[-1] < 1.01


def test_controller_levels_actual_rotation_near_axis_angle_pi():
    origin = [0., 0., 500., 126.96, 127.01, .59]
    pose = RotationSpace(origin).apply(origin, [6., -4.])
    frame = 0
    def measure():
        nonlocal frame
        frame += 1
        feature, _, _ = normal_error(rotation_matrix(pose).T @ [0., 0., -1.])
        return Observation(feature, pose.copy(), frame, frame*.1, np.zeros(2))
    def move(target):
        nonlocal pose
        pose = np.asarray(target)
    events = []
    servo = RotationServo(measure, lambda: pose.copy(), move, [np.deg2rad(.5)]*2,
                          record=lambda event, **data: events.append(event), clock=lambda: frame*.1+.01)
    servo.run()
    assert np.linalg.norm(measure().feature) < np.deg2rad(.5)
    assert 'rotation_calibration' in events and 'broyden' in events


@pytest.mark.parametrize('scheme', ['pose', 'shape'])
def test_level_then_identify_xy_and_persist(tmp_path, scheme):
    with_session = session_for(tmp_path, {'scheme': scheme, 'pickup_observe_z_mm': 300.})
    try:
        with_session.run_step('move_pick')
        with_session.run_step('detect_pick')
        result = with_session.data['auto_level_result']
        assert result['status'] == 'ready'
        assert result['geometry']['tilt_deg'] < 1.
        assert result['levelled_pose'][2] == pytest.approx(300.)
        assert np.linalg.matrix_rank(result['xy_jacobian']) == 2
        assert abs(result['xy_jacobian'][0][0]) == pytest.approx(800/300, rel=.01)
        assert with_session.context.get_robot().outputs == {}
    finally:
        with_session.close()
    resumed = LoaderSession(tmp_path/'profile.json', tmp_path/'devices.json', tmp_path/'session.json', mode='virtual')
    try:
        assert resumed.level_config is not None
        resumed.run_step('align_pick')
        assert resumed.data['phase'] == 'pick_aligned'
    finally:
        resumed.close()


def test_offset_target_survives_reference_and_pickup(tmp_path):
    session = session_for(tmp_path, {'camera_to_magnet_offset_tcp_mm': [5., 0., 0.]})
    try:
        path = run_pick_phase(session, tmp_path/'artifacts')
        payload = json.loads(path.read_text(encoding='utf-8'))
        assert session.data['holding'] is True
        assert payload['image_geometry'] == 'rectified'
        assert payload['target_uv'][0] < 400.
        np.testing.assert_allclose(payload['ring_center_uv'], payload['target_uv'], atol=1.)
        events = [e['event'] for e in session.data['events']]
        assert events.index('level_xy_calibrated') < events.index('magnet_output')
        from loader_app.pick_uv import validate_pick_reference
        validate_pick_reference(payload, session.piece, session.data, 'virtual')
    finally:
        session.close()


def test_failed_level_blocks_motion_and_survives_reload(tmp_path, monkeypatch):
    session = session_for(tmp_path)
    session.run_step('move_pick')
    monkeypatch.setattr(session.level_runtime, 'measure', lambda: (_ for _ in ()).throw(MeasurementError('missing rim')))
    try:
        with pytest.raises(MeasurementError, match='missing rim'):
            session.run_step('detect_pick')
        assert session.data['blocked'] and session.data['active_step'] == 'auto_level'
        assert session.context.get_robot().outputs == {}
        with pytest.raises(ServiceError):
            session.run_step('descend_pick')
    finally:
        session.close()
    resumed = LoaderSession(tmp_path/'profile.json', tmp_path/'devices.json', tmp_path/'session.json', mode='virtual')
    try:
        assert resumed.data['blocked']
    finally:
        resumed.close()


def test_changed_height_rejects_learned_xy(tmp_path):
    session = session_for(tmp_path)
    try:
        session.run_step('move_pick'); session.run_step('detect_pick')
        robot = session.context.get_robot()
        moved = robot.get_tcp_pose(); moved.z += 5.
        robot.move(moved)
        from loader_app.auto_level.runtime import learned_xy
        with pytest.raises(ServiceError, match='高度或姿态'):
            learned_xy(session, robot)
    finally:
        session.close()


def test_contact_path_follows_surface_normal():
    camera_rotation = np.diag([1., -1., -1.])
    pose = [20., 30., 500., 0., 10., 0.]
    target = approach_pose(pose, 100., camera_rotation)
    direction = rotation_matrix(pose) @ camera_rotation[:, 2]
    displacement = np.array(target.as_list()[:3])-pose[:3]
    np.testing.assert_allclose(np.cross(direction, displacement), 0., atol=1e-7)
    back = approach_pose(target.as_list(), 500., camera_rotation)
    np.testing.assert_allclose(back.as_list(), pose, atol=1e-7)


def test_real_config_rejects_example_before_hardware(tmp_path):
    session = session_for(tmp_path)
    try:
        with pytest.raises(ConfigError, match='hardware'):
            LevelConfig({}, session.piece, False)
        with pytest.raises(ConfigError, match='安装误差'):
            LevelConfig({'tool_approach_axis_tcp': [1., 0., 0.]}, session.piece, True)
        with pytest.raises(ConfigError, match='未知'):
            LevelConfig({'unknown': True}, session.piece, True)
    finally:
        session.close()


def ellipse_payload():
    camera = CameraModel([[800, 0, 400], [0, 800, 300], [0, 0, 1]], [0.]*5, [800, 600])
    holes = []
    for angle in np.arange(8)*2*np.pi/8:
        x, y = 400+100*np.cos(angle), 300+100*np.sin(angle)
        holes.append(dict(status='ok', confidence=.99, center=dict(x=x, y=y),
            detection_bbox=dict(x1=x-10, y1=y-10, x2=x+10, y2=y+10),
            ellipse=dict(center_x=x, center_y=y, semi_major_axis_px=5., semi_minor_axis_px=4.,
                         rotation_angle_deg=20., major_axis_length_px=10., minor_axis_length_px=8.),
            fit_quality=dict(valid=True, stability_checked=True, flags=[])))
    return camera, dict(code=200, data=dict(algorithm='polar_radial_algebraic_ellipse_v1',
        center_definition='fitted_outer_ellipse_center', coordinate_frame='original_image_pixels', units='px',
        image_size=dict(width=800, height=600), check_stability=True, bbox_expansion_fraction=.1, holes=holes))


def test_ellipse_protocol_accepts_complete_ring():
    camera, payload = ellipse_payload()
    fits = parse_ellipses(payload, camera, 8)
    assert len(fits) == 8 and all(f['diameter'] > 0 for f in fits)


def test_unified_ellipse_endpoint_and_class_mapping(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from loader_app.auto_level.ellipse_client import (
        EllipseArrayClient, ellipse_class_for_model, ellipse_refinement_url)
    from parameters import phase1, rotary_pick, six_point

    assert ellipse_refinement_url("http://service/api/usb_hole7_ellipse_refine") == \
        "http://service/api/usb_hole_ellipse_refine"
    assert ellipse_refinement_url("http://service/api/usb_hole11_ellipse_refine") == \
        "http://service/api/usb_hole_ellipse_refine"
    assert ellipse_refinement_url("http://service/api/usb_hole_ellipse_refine") == \
        "http://service/api/usb_hole_ellipse_refine"
    assert ellipse_class_for_model(phase1.PICK_MODEL) == "hole7_on_table"
    assert ellipse_class_for_model(six_point.BASE_MODEL) == "hole7_on_mid"
    assert ellipse_class_for_model(rotary_pick.PICK_MODEL) == "hole11_on_table"
    assert ellipse_class_for_model("base_hole_circle_fit") == "basehole"

    camera, payload = ellipse_payload()
    client = EllipseArrayClient(SimpleNamespace(base_url="http://service", timeout_s=1.),
        camera, 8, "/api/usb_hole_ellipse_refine", "hole7_on_table")
    post = Mock(return_value=Mock(json=Mock(return_value=payload)))
    monkeypatch.setattr(client.http, "post", post)
    try:
        points, diameters, returned = client.detect(np.zeros((600, 800, 3), np.uint8))
    finally:
        client.close()
    assert len(points) == len(diameters) == 8 and returned is payload
    assert post.call_args.args[0] == "http://service/api/usb_hole_ellipse_refine"
    assert post.call_args.kwargs["params"] == {
        "class_name": "hole7_on_table", "conf": 0.5, "check_stability": "true"}


@pytest.mark.parametrize('failure', ['missing', 'review', 'old_roi', 'wrong_coordinates', 'bad_axes'])
def test_ellipse_protocol_rejects_unsafe_observations(failure):
    camera, payload = ellipse_payload()
    data = payload['data']
    if failure == 'missing': data['holes'].pop()
    if failure == 'review': data['holes'][0]['status'] = 'review'
    if failure == 'old_roi': data['bbox_expansion_fraction'] = .05
    if failure == 'wrong_coordinates': data['coordinate_frame'] = 'roi_pixels'
    if failure == 'bad_axes': data['holes'][0]['ellipse']['semi_minor_axis_px'] = -1.
    with pytest.raises(MeasurementError):
        parse_ellipses(payload, camera, 8)


@pytest.mark.parametrize('points', [4, 6])
def test_full_workflow_with_auto_level(tmp_path, points, monkeypatch):
    import workflow
    if points == 6:
        from loader_app.scene import PickPlaceVision
        original_world = PickPlaceVision.world_ring
        tilt = cv2.Rodrigues(np.radians([3., -2., 0.]))[0]
        def world_ring(vision, piece, stage):
            ring = original_world(vision, piece, stage)
            if stage == 'place':
                center = ring.mean(axis=0)
                ring = (ring-center) @ tilt.T + center
            return ring
        monkeypatch.setattr(PickPlaceVision, 'world_ring', world_ring)
    session = session_for(tmp_path, points=points)
    session.close()
    # Let the unified runner own a new session, with the same explicit profile/device paths.
    result = workflow.main(['--all', '--mode', 'virtual', '--auto-level', '--points', str(points),
        '--profile', str(tmp_path/'profile.json'), '--settings', str(tmp_path/'devices.json'),
        '--session', str(tmp_path/'pipeline.json'), '--no-telemetry', '--no-save-plot'])
    assert result == 0
    data = json.loads((tmp_path/'pipeline.json').read_text(encoding='utf-8'))
    assert data['phase'] == 'complete' and data['holding'] is False
    assert data['auto_level_result']['status'] == 'ready'
    if points == 6:
        destination = data['auto_level_destination']
        assert destination['status'] == 'ready' and destination['geometry']['tilt_deg'] < 1.
        assert angular_distance(data['pick_aligned_pose'], destination['levelled_pose']) > 2.
        events = [event['event'] for event in data['events']]
        assert events.index('level_pick_ready') < events.index('magnet_output')
        assert events.index('base_level_ready') < events.index('uv_six_point_aligned')


def test_distorted_unequal_focal_camera_levels_and_rectifies(tmp_path):
    session = session_for(tmp_path, calibrated_camera=True)
    try:
        session.run_step('move_pick'); session.run_step('detect_pick'); session.run_step('align_pick')
        assert session.data['phase'] == 'pick_aligned'
        assert session.data['auto_level_result']['geometry']['tilt_deg'] < 1.
        ring = session.data['pick_ring']
        assert ring['radius'] == pytest.approx(80., abs=1.)
    finally:
        session.close()


def test_destination_tilt_is_checked_before_placement(tmp_path):
    session = session_for(tmp_path)
    try:
        robot = session.context.get_robot()
        pose = session.piece.transfer_path[-1].pose
        tilted = RotationSpace(pose, session.level_config.camera_rotation).apply(pose, [6., -4.])
        robot.move(Pose.from_sequence(tilted))
        session.data.update(phase='above_base', pose=tilted.tolist(), holding=True)
        with pytest.raises(ServiceError, match='底座平面'):
            session.level_runtime.verify_destination()
        assert session.data['blocked'] and robot.outputs == {}
    finally:
        session.close()


def test_xy_identification_rejects_noise_before_probing(tmp_path, monkeypatch):
    from types import SimpleNamespace
    session = session_for(tmp_path)
    try:
        robot = session.context.get_robot()
        initial = robot.get_tcp_pose().as_list()
        samples = iter([[400., 300.], [405., 300.], [395., 300.]])
        monkeypatch.setattr(session, 'observe_ring', lambda *a: (None, None, None,
                            SimpleNamespace(center=np.array(next(samples)))))
        with pytest.raises(ServiceError, match='噪声'):
            session.level_runtime.calibrate_xy(robot)
        np.testing.assert_allclose(robot.get_tcp_pose().as_list(), initial)
        assert robot.outputs == {}
    finally:
        session.close()


def test_level_only_cli_writes_reusable_session_without_pickup(tmp_path):
    from auto_cam_level import run
    session = session_for(tmp_path)
    session.close()
    assert run(['--mode', 'virtual', '--no-telemetry', '--profile', str(tmp_path/'profile.json'),
                '--settings', str(tmp_path/'devices.json'), '--runs-dir', str(tmp_path/'runs')]) == 0
    paths = list((tmp_path/'runs').rglob('session.json'))
    assert len(paths) == 1
    data = json.loads(paths[0].read_text(encoding='utf-8'))
    assert data['phase'] == 'pick_observed' and data['holding'] is False
    assert data['auto_level_result']['status'] == 'ready'
    assert not any(event['event'] == 'magnet_output' for event in data['events'])


@pytest.mark.parametrize('failure', ['duplicate', 'noise', 'singular', 'spin'])
def test_rotation_controller_rejects_bad_feedback_or_motion(failure):
    pose = [0., 0., 500., 0., 0., 0.]
    moves = []
    def measure():
        noise = np.ones(2) if failure == 'noise' else np.zeros(2)
        return Observation(np.zeros(2), pose, 1, 1., noise)
    servo = RotationServo(measure, lambda: pose, lambda p: moves.append(p), [.01]*2, clock=lambda: 1.1)
    with pytest.raises((MeasurementError, RuntimeError)):
        if failure == 'singular':
            servo.validate_jacobian([[1., 1.], [1., 1.]])
        elif failure == 'spin':
            servo.move_checked([0., 0., 500., 0., 0., .2])
        else:
            servo.sample(); servo.sample()
    assert moves == []


def test_destination_failure_keeps_magnet_on_and_blocks_session(tmp_path, monkeypatch):
    from loader_app.auto_level.runtime import LevelRuntime, ensure_destination_levelled
    session = session_for(tmp_path)
    try:
        robot = session.context.get_robot()
        pose = session.piece.transfer_path[-1].pose
        robot.move(Pose.from_sequence(pose))
        robot.set_digital_output(session.piece.magnetic_do, session.piece.magnetic_on)
        session.data.update(phase='above_base', pose=pose, holding=True)
        monkeypatch.setattr(LevelRuntime, 'measure', lambda self: (_ for _ in ()).throw(MeasurementError('base missing')))
        with pytest.raises(MeasurementError, match='base missing'):
            ensure_destination_levelled(session)
        assert session.data['blocked'] and session.data['active_step'] == 'auto_level_place'
        assert session.data['holding'] is True
        assert robot.outputs[session.piece.magnetic_do] == session.piece.magnetic_on
        assert 'auto_level_destination' not in session.data
    finally:
        session.close()
    resumed = LoaderSession(tmp_path/'profile.json', tmp_path/'devices.json', tmp_path/'session.json', mode='virtual')
    try:
        assert resumed.data['blocked'] and resumed.data['holding'] is True
    finally:
        resumed.close()


def test_destination_level_refuses_empty_gripper_before_motion(tmp_path):
    from loader_app.auto_level.runtime import ensure_destination_levelled
    session = session_for(tmp_path)
    try:
        initial = session.context.get_robot().get_tcp_pose().as_list()
        session.data.update(phase='above_base', holding=False)
        with pytest.raises(ServiceError, match='持件'):
            ensure_destination_levelled(session)
        assert session.context.get_robot().get_tcp_pose().as_list() == initial
    finally:
        session.close()


def test_six_point_yaw_preserves_tilted_base_normal():
    from types import SimpleNamespace
    from phase2_six_point import UVSixPointSession
    from loader_app.geometry import rotation
    session = UVSixPointSession.__new__(UVSixPointSession)
    session.level_config = SimpleNamespace(signature='test', camera_rotation=np.diag([1., -1., -1.]))
    pose = Pose(10., 20., 500., 5., -8., 0.)
    session.data = {'auto_level_destination': dict(status='ready', signature='test', levelled_pose=pose.as_list())}
    normal = rotation(pose) @ session.level_config.camera_rotation[:, 2]
    target = session.servo_target(pose, [2., -3., 30.])
    np.testing.assert_allclose(rotation(target) @ session.level_config.camera_rotation[:, 2], normal, atol=1e-10)
    np.testing.assert_allclose(session._actual_servo_action(pose, target), [2., -3., 30.], atol=1e-8)
