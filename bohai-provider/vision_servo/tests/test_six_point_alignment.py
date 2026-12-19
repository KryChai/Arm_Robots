"""Regression coverage for symmetry boundaries, partial visibility and bounded motion."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from loader_app.core.exceptions import ConfigError, ServiceError
from loader_app.core.types import Pose, Frame
from loader_app.geometry import planar_delta
from loader_app.profile import ServoPolicy
from loader_app.reporting import compare_uv_holes
from loader_app.session import write_json
from parameters import six_point as PARAMS
from parameters.build import profile, settings
from phase2_six_point import UVRing, UVSixPointSession


def ring(angle=0., visible=None, count=12):
    center = np.array([400., 300.])
    theta = np.radians(np.arange(count)*360/count+angle)
    holes = center+100*np.column_stack((np.cos(theta), np.sin(theta)))
    if visible is not None:
        holes = holes[visible]
    order = np.argsort(np.arctan2(holes[:, 1]-center[1], holes[:, 0]-center[0]))
    return UVRing(center, holes[order], 100., 0.)


def controller(tmp_path=None):
    session = object.__new__(UVSixPointSession)
    session.tuning = session.TUNING
    session.key = session.KEY
    session.piece = SimpleNamespace(expected_holes=12, min_required_holes=8,
        alignment=ServoPolicy(position_px=4., angle_deg=.4, max_step_mm=3., max_step_deg=2.))
    session.source_ring = ring()
    session.reference_ring = session.source_ring
    session.data = {'uv_six_point': {'source_origin': 'test'}, 'events': []}
    session.context = SimpleNamespace(is_virtual=True, raise_if_cancelled=lambda: None,
        wait=lambda *a: None, log=lambda *a, **kw: None)
    session.record = lambda event, **data: session.data['events'].append((event, data))
    session._base_holes_ordered = None
    session.persist_session = False
    if tmp_path is not None:
        session.session_path = tmp_path/'session.json'
    return session


def observation(session, target, previous=None):
    center, holes = session._source_features()
    ordered = session._order_target_holes(target, previous, center, holes)
    error = session._feature(center, holes, target, ordered)
    return ordered, error


@pytest.mark.parametrize('start,stop', [(14.9, 15.4), (-14.9, -15.4), (44.9, 45.4)])
def test_yaw_difference_remains_continuous_across_half_pitch(start, stop):
    session = controller()
    ordered, before = observation(session, ring(start))
    _, after = observation(session, ring(stop), ordered)
    change = session._feature_difference(after, before)
    np.testing.assert_allclose(np.degrees(change[2:]), stop-start, atol=1e-8)
    assert session.data['uv_six_point']['control_reference_indices'] == [0, 6]


def test_boundary_crossing_probe_produces_correct_yaw_jacobian():
    session = controller()
    ordered, before = observation(session, ring(14.9))
    _, after = observation(session, ring(15.4), ordered)
    policy = session.piece.alignment
    column = session._normalized_feature(session._feature_difference(after, before), policy) / (.5/policy.max_step_deg)
    np.testing.assert_allclose(column[2:], policy.max_step_deg/policy.angle_deg, atol=1e-8)


def test_partial_ring_uses_same_holes_in_control_plot_and_report(tmp_path):
    session = controller(tmp_path)
    target = ring(0., [0, 1, 2, 3, 6, 7, 8, 9])
    ordered, error = observation(session, target)
    assert session._is_converged(error, session.piece.alignment)
    points = session._six_points(target, ordered)
    indices = session._control_target_indices()
    np.testing.assert_allclose(points[4:], ordered[indices])
    frame = Frame(np.zeros((600, 800, 3), dtype=np.uint8), timestamp=1.)
    session._report_final_holes(frame, target, ordered, 0, np.degrees(error[2:]))
    report = session.data['uv_six_point']['hole_comparison']
    assert report['visible_holes'] == 8 and report['expected_holes'] == 12
    assert report['max_error_px'] < 1e-8
    assert [row['hole'] for row in report['holes']] == (session._target_slots()+1).tolist()


def test_initial_missing_preferred_control_hole_selects_visible_pair():
    session = controller()
    # Source starts at -150 degrees; hide that physical hole and three others.
    visible = [0, 1, 2, 3, 4, 5, 8, 9]
    ordered, error = observation(session, ring(0., visible))
    control = session._reference_hole_indices()
    assert all(k in session._target_slots() for k in control)
    assert session._is_converged(error, session.piece.alignment)
    assert session._six_points(ring(0., visible), ordered).shape == (6, 2)


def test_noncontrol_occlusion_preserves_identity_and_difference():
    session = controller()
    ordered, before = observation(session, ring(1.))
    control = session._reference_hole_indices().tolist()
    visible = [k for k in range(12) if k not in (1, 2)]
    angle = math.radians(.2)
    rotate = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    target = ring(1.2)
    target.holes = (ordered[visible]-target.center) @ rotate.T + target.center
    _, after = observation(session, target, ordered)
    assert session._reference_hole_indices().tolist() == control
    np.testing.assert_allclose(np.degrees(session._feature_difference(after, before)[2:]), .2, atol=1e-8)


def test_lost_locked_control_hole_stops_instead_of_relabeling():
    session = controller()
    ordered, _ = observation(session, ring())
    locked = session._reference_hole_indices().copy()
    # Remove the target point corresponding to the first frozen source identity.
    target = ring()
    target.holes = np.delete(target.holes, session._control_target_indices()[0], axis=0)
    with pytest.raises(ServiceError, match='控制孔丢失'):
        observation(session, target, ordered)
    np.testing.assert_array_equal(session._reference_hole_indices(), locked)


def test_partial_mapping_is_reused_after_session_reconstruction():
    first = controller()
    ordered, before = observation(first, ring(3., [0, 1, 2, 3, 6, 7, 8, 9]))
    restored = controller()
    restored.data = json.loads(json.dumps(first.data))
    np.testing.assert_allclose(restored._saved_target_holes(), ordered)
    _, after = observation(restored, ring(3.1, [0, 1, 2, 3, 6, 7, 8, 9]), restored._saved_target_holes())
    np.testing.assert_allclose(np.degrees(restored._feature_difference(after, before)[2:]), .1, atol=1e-8)


@pytest.mark.parametrize('actual', [[0., 0., 90.], [0., 0., -180.]])
def test_alignment_does_not_reset_legal_transfer_yaw(actual):
    session = controller()
    reference = [0., 0., 180.] if actual[2] == -180 else [0., 0., 0.]
    session.data['pick_aligned_pose'] = [0., 0., 500., *reference]
    robot = SimpleNamespace(get_tcp_pose=lambda: Pose(0., 0., 500., *actual),
                            move_tcp_joint=lambda *a, **kw: pytest.fail('unexpected wrist reset'))
    class Observed(Exception):
        pass
    def observe(*a, **kw):
        raise Observed()
    session._observe_with_association = observe
    with pytest.raises(Observed):
        session.center_place(robot, None)


def test_nonplanar_transfer_is_rejected_before_motion():
    session = controller()
    session.data['pick_aligned_pose'] = [0., 0., 500., 0., 0., 0.]
    robot = SimpleNamespace(get_tcp_pose=lambda: Pose(0., 0., 500., 0., 5., 0.),
                            move_tcp_joint=lambda *a, **kw: pytest.fail('unexpected wrist reset'))
    with pytest.raises(ServiceError, match='非平面'):
        session.center_place(robot, None)


def test_minimum_step_cannot_exceed_custom_policy_limits():
    session = controller()
    jacobian = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], float)
    policy = ServoPolicy(max_step_mm=.1, max_step_deg=.01)
    with pytest.raises(ConfigError, match='MIN_STEP'):
        session._solve_step(jacobian, np.array([5., 0., .02, .02]), policy)


def test_zero_optimal_yaw_does_not_invent_rotation():
    session = controller()
    jacobian = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], float)
    result = session._solve_step(jacobian, np.array([0., 0., .02, -.02]), session.piece.alignment)
    assert result[2] == 0.


def test_final_commands_respect_maximum_steps():
    session = controller()
    jacobian = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], float)
    policy = session.piece.alignment
    for error in (np.array([100., 100., 1., 1.]), np.array([4.01, 0., .007, .007])):
        delta = session._solve_step(jacobian, error, policy)
        assert np.linalg.norm(delta[:2]) <= policy.max_step_mm+1e-12
        assert abs(delta[2]) <= policy.max_step_deg


def test_full_six_point_pipeline_with_partial_target_and_final_verify(tmp_path, monkeypatch):
    import workflow
    from loader_app.scene import PickPlaceVision
    original = PickPlaceVision.world_ring
    def world_ring(self, piece, stage):
        points = original(self, piece, stage)
        return points[[0, 1, 2, 3, 6, 7, 8, 9]] if stage == 'place' else points
    monkeypatch.setattr(PickPlaceVision, 'world_ring', world_ring)
    write_json(tmp_path/'profile.json', profile('virtual', 6))
    write_json(tmp_path/'devices.json', settings())
    result = workflow.main(['--all', '--mode', 'virtual', '--points', '6', '--no-telemetry', '--no-save-plot',
        '--profile', str(tmp_path/'profile.json'), '--settings', str(tmp_path/'devices.json'),
        '--session', str(tmp_path/'session.json')])
    assert result == 0
    data = json.loads((tmp_path/'session.json').read_text(encoding='utf-8'))
    assert data['phase'] == 'complete' and data['holding'] is False
    report = data['uv_six_point']['hole_comparison']
    assert len(report['holes']) == 8
    assert report['max_error_px'] < 10.
