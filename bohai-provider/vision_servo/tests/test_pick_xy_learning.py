"""M2 arithmetic, rejection rollback and real production-path virtual integration."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import Mock

import numpy as np
import pytest

from loader_app.auto_level.config import LevelConfig
from loader_app.auto_level.xy_learning import RLSXY, XYLearningSettings, XYObservation
from loader_app.core.exceptions import ConfigError, ServiceError
from loader_app.core.types import Pose
from loader_app.session import LoaderSession
from test_auto_cam_level import session_for


def pair(dq=(.5,0),ds=(11,1)):
    before=XYObservation([400.,300.],[0.]*6,1,1.,.02,'fixture',12)
    after=XYObservation((np.array(before.center)+ds).tolist(),[*dq,0.,0.,0.,0.],2,2.,.02,'fixture',12)
    return before,after


def test_rls_matches_batch_regularized_least_squares_and_joseph_covariance():
    initial=np.diag([20.,20.])
    est=RLSXY(initial,XYLearningSettings(forgetting=1.))
    dq=np.array([[.5,0],[0,.5],[.4,.4]])
    ds=np.array([[11,1],[.5,9],[9.2,8]])
    for motion,shift in zip(dq,ds):
        assert est.update(*pair(motion,shift),now=2.)['accepted']
    normal=np.eye(2)/25+dq.T@dq
    np.testing.assert_allclose(est.J,np.linalg.solve(normal,initial.T/25+dq.T@ds).T)
    np.testing.assert_allclose(est.P,np.linalg.inv(normal))


@pytest.mark.parametrize('reason,before_change,after_change',[
    ('context_changed',{},dict(context='other')),
    ('unpaired_observations',{},dict(frame_id=1)),
    ('stale_observation',dict(timestamp=-40.),{}),
    ('observation_gap_or_hole_set',{},dict(pair_eligible=False)),
    ('hole_count_changed',{},dict(hole_count=8)),
    ('motion_too_small',{},dict(tcp=[.01,0,0,0,0,0])),
    ('outside_learning_range',{},dict(tcp=[2.,0,0,0,0,0])),
    ('visual_change_too_small',{},dict(center=[401.,300.])),
    ('height_changed',{},dict(tcp=[.5,0,.2,0,0,0])),
    ('orientation_changed',{},dict(tcp=[.5,0,0,0,.2,0])),
    ('residual_outlier',{},dict(center=[500.,300.])),
    ('update_too_large',{},dict(center=[425.,300.])),
])
def test_rejection_preserves_both_matrix_and_covariance(reason,before_change,after_change):
    est=RLSXY(np.diag([20.,20.]))
    before,after=pair()
    J,P=est.J.copy(),est.P.copy()
    result=est.update(replace(before,**before_change),replace(after,**after_change),now=2.)
    assert not result['accepted'] and result['reason']==reason
    np.testing.assert_array_equal(est.J,J)
    np.testing.assert_array_equal(est.P,P)


def test_reference_and_condition_rejection_preserve_rls_history():
    for cfg in (XYLearningSettings(max_reference_change=.001),XYLearningSettings(max_condition=1.01)):
        est=RLSXY(np.diag([20.,20.]),cfg)
        result=est.update(*pair(),now=2.)
        assert not result['accepted']
        np.testing.assert_array_equal(est.P,np.eye(2)*25)


@pytest.mark.parametrize('options',[dict(mode='unknown'),dict(forgetting=1.1),dict(initial_covariance=0),
                                   dict(min_motion_mm=2),dict(noise_sigmas=True),dict(max_condition=0)])
def test_invalid_learning_settings_fail_before_device_access(tmp_path,options):
    session=session_for(tmp_path,{'xy_learning':{'mode':'fixed'}})
    try:
        with pytest.raises(ConfigError,match='调平配置无效'):
            LevelConfig({'xy_learning':options},session.piece,True)
    finally:
        session.close()


def ready_session(tmp_path,mode='online'):
    session=session_for(tmp_path,{'virtual_initial_tilt_deg':[0.,0.],
                                 'xy_learning':dict(mode=mode,min_pixel_motion_px=.1,min_motion_mm=.01)})
    session.run_step('move_pick');session.run_step('detect_pick')
    session.piece.pickup.max_step_mm=1.
    session.piece.pickup.gain_min=session.piece.pickup.gain_max=.3
    # Controlled initial-estimate error; images still come from the physical virtual projection.
    session.data['auto_level_result']['xy_jacobian']=(.9*np.array(session.data['auto_level_result']['xy_jacobian'])).tolist()
    session.save(update_pose=False)
    events=[]
    record=session.record
    def capture(event,**values):
        events.append(dict(event=event,**values))
        return record(event,**values)
    session.record=capture
    return session,events


def test_online_m2_controls_with_updated_J_and_measured_motion(tmp_path,monkeypatch):
    session,events=ready_session(tmp_path)
    try:
        robot=session.context.get_robot()
        move=robot.move_tcp_joint
        def offset_feedback(target,**kw):
            actual=Pose.from_sequence(target.as_list());actual.x+=.005
            return move(actual,**kw)
        monkeypatch.setattr(robot,'move_tcp_joint',offset_feedback)
        initial=np.array(session.data['auto_level_result']['xy_jacobian'])
        session.run_step('align_pick')
        result=session.data['pick_xy_learning']
        assert result['method']=='M2' and result['accepted']>0 and result['status']=='complete'
        assert np.linalg.eigvalsh(result['covariance'])[0]>0
        assert not np.allclose(result['J'],initial)
        np.testing.assert_allclose(session.data['auto_level_result']['xy_jacobian'],initial)
        observations=[e for e in events if e['event']=='pick_xy_measurement']
        predictions=[e for e in events if e['event']=='pick_xy_prediction']
        controls=[e for e in events if e['event']=='pick_control']
        assert len(predictions)==len(controls)
        assert all(np.linalg.norm(e['delta_xy_mm'])<=1+1e-8 for e in controls)
        for p,command in zip(predictions,controls):
            np.testing.assert_allclose(p['actual_delta_xy_mm'],np.array(command['delta_xy_mm'])+[.005,0],atol=1e-8)
        np.testing.assert_allclose(session.data['pick_ring']['center'],observations[-1]['observation']['center'])
        assert session.data['phase']=='pick_aligned' and not robot.outputs
    finally:
        session.close()


def test_shadow_learns_without_changing_fixed_control_actions(tmp_path):
    traces=[]
    for mode in ('fixed','shadow'):
        session,events=ready_session(tmp_path/mode,mode)
        try:
            session.run_step('align_pick')
            traces.append([e['delta_xy_mm'] for e in events if e['event']=='pick_control'])
            if mode=='fixed':
                assert session.data['pick_xy_learning']['method']=='M0'
                assert not any(e['event']=='pick_xy_jacobian_update' for e in events)
            if mode=='shadow':
                result=session.data['pick_xy_learning']
                assert result['accepted']>0
                np.testing.assert_allclose(result['control_J'],result['initial_J'])
                assert not np.allclose(result['J'],result['initial_J'])
        finally:
            session.close()
    np.testing.assert_allclose(traces[0],traces[1],atol=1e-8)


def test_repeated_alignment_reuses_model_without_crossing_observation_pairs(tmp_path):
    session,events=ready_session(tmp_path)
    try:
        session.run_step('align_pick')
        first=session.data['pick_xy_learning']
        assert first['accepted']>0
        first_epoch=first['epoch']
        session.run_step('align_pick')
        second=session.data['pick_xy_learning']
        assert second['epoch']!=first_epoch and second['accepted']==0
        assert second['resumed_from_epoch'] == first_epoch
        np.testing.assert_array_equal(second['starting_covariance'],first['covariance'])
        np.testing.assert_array_equal(second['starting_J'],first['J'])
        assert not any(e['event'] == 'pick_xy_prediction' and e['epoch'] == second['epoch'] for e in events)
    finally:
        session.close()


def next_workpiece(tmp_path, session_name, options):
    session = LoaderSession(tmp_path/'profile.json', tmp_path/'devices.json', tmp_path/session_name,
                            mode='virtual', auto_level=options)
    session.piece.pickup.max_step_mm = 1.
    session.piece.pickup.gain_min = session.piece.pickup.gain_max = .3
    session.run_step('move_pick')
    return session


def test_new_workpiece_at_same_point_skips_probes_and_continues_m2(tmp_path, monkeypatch):
    first_session,_ = ready_session(tmp_path)
    try:
        first_session.run_step('align_pick')
        first = first_session.data['pick_xy_learning']
        options = first_session.level_config.data
    finally:
        first_session.close()

    second = next_workpiece(tmp_path, 'next.json', options)
    try:
        probe = Mock(side_effect=AssertionError('same workpoint must reuse XY calibration'))
        monkeypatch.setattr(second.level_runtime, 'calibrate_xy', probe)
        second.run_step('detect_pick')
        second.run_step('align_pick')
        learning = second.data['pick_xy_learning']
        probe.assert_not_called()
        assert learning['resumed_from_epoch'] == first['epoch'] and learning['accepted'] > 0
        np.testing.assert_array_equal(learning['starting_J'], first['J'])
        np.testing.assert_array_equal(learning['starting_covariance'], first['covariance'])
        np.testing.assert_array_equal(second.data['auto_level_result']['xy_jacobian'], first['initial_J'])
    finally:
        second.close()


def test_another_workpoint_starts_from_its_own_calibration(tmp_path):
    session,_ = ready_session(tmp_path)
    try:
        session.run_step('align_pick')
        first = session.data['pick_xy_learning']
        options = session.level_config.data
    finally:
        session.close()

    other = next_workpiece(tmp_path, 'other.json', options)
    try:
        robot = other.robot('pick')
        pose = robot.get_tcp_pose()
        pose.x += 2.
        robot.move(pose)
        other.save()
        other.run_step('detect_pick')
        other.run_step('align_pick')
        second = other.data['pick_xy_learning']
        assert any(e['event'] == 'level_xy_calibrated' for e in other.data['events'])
        assert second['resumed_from_epoch'] is None
        np.testing.assert_array_equal(second['starting_J'], second['initial_J'])
        np.testing.assert_array_equal(second['starting_covariance'], np.eye(2)*25)
    finally:
        other.close()

    returned = next_workpiece(tmp_path, 'returned.json', options)
    try:
        returned.run_step('detect_pick')
        returned.run_step('align_pick')
        assert returned.data['pick_xy_learning']['resumed_from_epoch'] == first['epoch']
    finally:
        returned.close()


def test_fresh_process_ignores_saved_learning_snapshot(tmp_path):
    session,_ = ready_session(tmp_path)
    try:
        session.run_step('align_pick')
        assert session.data['pick_xy_learning']['accepted'] > 0
    finally:
        session.close()
    code = (
        'from loader_app.session import LoaderSession; import sys; '
        's = LoaderSession(*sys.argv[1:], mode="virtual"); '
        's.run_step("align_pick"); s.close()'
    )
    child = subprocess.run([sys.executable, '-c', code, str(tmp_path/'profile.json'),
                            str(tmp_path/'devices.json'), str(tmp_path/'session.json')],
                           cwd=Path(__file__).resolve().parents[1], capture_output=True,
                           text=True, errors='replace', timeout=30)
    assert child.returncode == 0, child.stderr
    learning = json.loads((tmp_path/'session.json').read_text(encoding='utf-8'))['pick_xy_learning']
    assert learning['resumed_from_epoch'] is None
    np.testing.assert_array_equal(learning['starting_J'], learning['initial_J'])
    np.testing.assert_array_equal(learning['starting_covariance'], np.eye(2)*25)


def test_interrupted_visit_preserves_last_successful_state(tmp_path, monkeypatch):
    session,_ = ready_session(tmp_path)
    try:
        session.run_step('align_pick')
        first = session.data['pick_xy_learning']
        options = session.level_config.data
    finally:
        session.close()

    retry = next_workpiece(tmp_path, 'retry.json', options)
    try:
        retry.run_step('detect_pick')
        record = retry.record
        accepted_before_abort = []

        def interrupt(event, **values):
            record(event, **values)
            if event == 'pick_xy_jacobian_update' and values['accepted']:
                accepted_before_abort.append(values['covariance'])
                raise ServiceError('interrupted after updating the local candidate')

        monkeypatch.setattr(retry, 'record', interrupt)
        with pytest.raises(ServiceError, match='interrupted after updating'):
            retry.run_step('align_pick')
        assert retry.data['blocked'] and accepted_before_abort
        assert not np.array_equal(accepted_before_abort[0], first['covariance'])
    finally:
        retry.close()

    returned = next_workpiece(tmp_path, 'ok.json', options)
    try:
        returned.run_step('detect_pick')
        returned.run_step('align_pick')
        learning = returned.data['pick_xy_learning']
        assert learning['resumed_from_epoch'] == first['epoch']
        np.testing.assert_array_equal(learning['starting_covariance'], first['covariance'])
    finally:
        returned.close()


@pytest.mark.parametrize('fault',['noise','stale','duplicate','context'])
def test_bad_camera_data_blocks_before_xy_motion_or_magnet(tmp_path,monkeypatch,fault):
    session,events=ready_session(tmp_path)
    robot=session.context.get_robot()
    initial=robot.get_tcp_pose().as_list()
    observe=session.observe_ring
    count=0
    stamp=time.time()
    def broken(*args,**kw):
        nonlocal count
        result=observe(*args,**kw);count+=1
        frame,_,_,ring=result
        if fault=='noise' and count==2:
            ring.center=ring.center+[76.,0]
        elif fault=='stale':
            frame.timestamp=stamp-60
        elif fault=='duplicate':
            frame.timestamp=stamp
        elif fault=='context':
            session.data['auto_level_result']['target_uv'][0]+=1
        return result
    monkeypatch.setattr(session,'observe_ring',broken)
    monkeypatch.setattr(robot,'move_tcp_joint',Mock(side_effect=AssertionError('must not move on rejected data')))
    try:
        with pytest.raises(ServiceError):
            session.run_step('align_pick')
        assert session.data['blocked'] and session.data['pick_xy_learning']['status']=='failed'
        assert not robot.outputs
        np.testing.assert_allclose(robot.get_tcp_pose().as_list(),initial)
    finally:
        session.close()


def test_detection_retry_cannot_train_across_gap(tmp_path,monkeypatch):
    session,events=ready_session(tmp_path)
    observe=session.observe_ring
    count=0
    def retry(*args,**kw):
        nonlocal count
        result=observe(*args,**kw);count+=1
        if count==4:
            session._last_observation_metrics['attempt']=2
        return result
    monkeypatch.setattr(session,'observe_ring',retry)
    try:
        session.run_step('align_pick')
        rejected=[e for e in events if e['event']=='pick_xy_jacobian_update' and e['reason']=='observation_gap_or_hole_set']
        assert rejected
        for e in rejected:
            np.testing.assert_array_equal(e['covariance'],e['covariance_before'])
            np.testing.assert_array_equal(e['J'],e['J_before'])
    finally:
        session.close()


def test_old_checkpoint_keeps_fingerprint_and_fixed_behavior(tmp_path,monkeypatch):
    # Produce an old-format checkpoint using the exact old configuration serialization.
    import loader_app.auto_level.config as module
    real=module.LevelConfig
    with monkeypatch.context() as patch:
        patch.setattr(module,'LevelConfig',lambda raw,piece,virtual,**kw:real(raw,piece,virtual,legacy_xy=True))
        session=session_for(tmp_path)
        session.run_step('move_pick');session.run_step('detect_pick')
        old_signature=session.level_config.signature
        old_fingerprint=session.fingerprint
        session.close()
    restored=LoaderSession(tmp_path/'profile.json',tmp_path/'devices.json',tmp_path/'session.json',mode='virtual')
    try:
        assert restored.level_config.xy_learning.mode=='fixed'
        assert restored.level_config.signature==old_signature and restored.fingerprint==old_fingerprint
        assert 'xy_learning' not in restored.data['auto_level_config']
        restored.run_step('align_pick')
        assert not any(e['event']=='pick_xy_initialized' for e in restored.data['events'])
    finally:
        restored.close()
    with pytest.raises(ConfigError,match='会话与当前'):
        LoaderSession(tmp_path/'profile.json',tmp_path/'devices.json',tmp_path/'session.json',mode='virtual',auto_level={})
