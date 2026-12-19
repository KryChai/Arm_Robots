"""Session adapter for M2 on the final, rectified pickup ring observations."""
from collections import Counter
from dataclasses import asdict
import json
import hashlib
from pathlib import Path
import time
import uuid

import numpy as np

from loader_app.core.exceptions import ServiceError
from .runtime import learned_xy
from .xy_cache import find_pickup_xy_state, remember_pickup_xy_state
from .xy_learning import RLSXY, XYObservation


class PickXYLearning:
    def __init__(self,session,robot,initial_J):
        self.session,self.robot=session,robot
        self.settings=session.level_config.xy_learning
        self.method='M0' if self.settings.mode=='fixed' else 'M2'
        control=session.level_config.control
        try:
            self.estimator=RLSXY(initial_J,self.settings,position_mm=control.position_mm,angle_deg=control.arrival_deg)
        except ValueError as exc:
            raise ServiceError(f"取件 M2 初始矩阵无效: {exc}") from exc
        self.initial=self.estimator.J.copy()
        self.workpoint = session.data['auto_level_result']
        self.cached = find_pickup_xy_state(session, self.workpoint)
        self.starting_epoch = None
        self.reset_reason = 'fixed_mode' if self.settings.mode == 'fixed' else 'first_visit_in_process'
        if self.cached is not None and np.array_equal(self.cached.reference, self.initial):
            self.estimator.J = self.cached.jacobian.copy()
            self.estimator.P = self.cached.covariance.copy()
            self.starting_epoch = self.cached.epoch
            self.reset_reason = None
        elif self.cached is not None:
            self.reset_reason = 'initial_reference_changed'
        self.context=self.context_key()
        self.epoch=uuid.uuid4().hex
        self.previous=None
        self.pending=None
        self.frame_id=0
        self.last_frame_timestamp=-np.inf
        self.reasons=Counter()

    def context_key(self):
        s=self.session
        result=s.data.get('auto_level_result',{})
        return json.dumps(dict(signature=s.level_config.signature,
                    levelled_pose=result.get('levelled_pose'),target_uv=result.get('target_uv'),
                    initial_J=result.get('xy_jacobian'),focus=result.get('focus'),image_geometry='rectified',
                    feature='client_pixel_ring_fit',model=s.piece.pick_model),sort_keys=True)

    def __enter__(self):
        s=self.session
        s.data['pick_xy_learning']=dict(status='running',method=self.method,mode=self.settings.mode,
            epoch=self.epoch,signature=s.level_config.signature,initial_J=self.initial.tolist(),settings=asdict(self.settings),
            starting_J=self.estimator.J.tolist(),starting_covariance=self.estimator.P.tolist(),
            resumed_from_epoch=self.starting_epoch)
        hashes={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in ('pick_xy.py','xy_learning.py','xy_cache.py')}
        s.record('pick_xy_initialized',method=self.method,mode=self.settings.mode,epoch=self.epoch,
                 J=self.estimator.J.tolist(),covariance=self.estimator.P.tolist(),settings=asdict(self.settings),
                 resumed_from_epoch=self.starting_epoch,reset_reason=self.reset_reason,
                 image_geometry='rectified',feature='client_pixel_ring_fit',code_sha256=hashes)
        return self

    def __exit__(self,kind,value,traceback):
        s=self.session
        result=s.data['pick_xy_learning']
        result.update(status='failed' if kind else 'complete',J=self.estimator.J.tolist(),
                      control_J=self.matrix.tolist(),covariance=self.estimator.P.tolist(),
                      accepted=self.estimator.accepted,rejected=self.estimator.rejected,
                      rejection_reasons=dict(self.reasons),error=str(value) if kind else None)
        s.record('pick_xy_learning_finished',result=result)
        if kind is None and self.settings.mode != 'fixed':
            remember_pickup_xy_state(s, self.workpoint, self.cached, self.estimator, self.epoch)
        return False

    @property
    def matrix(self):
        return self.estimator.J if self.settings.mode=='online' else self.initial

    def observe(self,iteration):
        s,cfg,robot=self.session,self.session.level_config,self.robot
        control=cfg.control
        s.level_runtime.check_tool(robot)
        learned_xy(s,robot)  # Reject changed height/orientation before taking any control sample.
        if self.context_key()!=self.context:
            raise ServiceError('取件 XY 学习上下文已改变，必须重新调平/辨识')
        before=robot.get_tcp_pose()
        started=time.monotonic()
        centers,counts,eligible=[],[],True
        for _ in range(cfg.data['samples']):
            observation=s.observe_ring(s.piece,'pick',robot)
            frame,result,pose,ring=observation
            stamp=frame.timestamp
            if (not np.isfinite(stamp) or stamp<=self.last_frame_timestamp
                    or not 0<=time.time()-stamp<=self.settings.max_age_s):
                raise ServiceError('取件 XY 观测过期或帧时间戳重复')
            self.last_frame_timestamp=stamp
            if (frame.width,frame.height)!=cfg.camera.image_size:
                raise ServiceError('取件 XY 图像坐标系或分辨率改变')
            s.check_pose(pose,before,xyz_tolerance=control.position_mm,angle_tolerance=control.arrival_deg)
            eligible=eligible and s._last_observation_metrics.get('attempt',1)==1
            centers.append(ring.center.copy());counts.append(len(ring.holes))
        after=robot.get_tcp_pose()
        s.check_pose(after,before,xyz_tolerance=control.position_mm,angle_tolerance=control.arrival_deg)
        s.level_runtime.check_tool(robot)
        learned_xy(s,robot)
        if self.context_key()!=self.context:
            raise ServiceError('取件 XY 学习上下文已改变，必须重新调平/辨识')
        noise=float(np.linalg.norm(np.std(centers,axis=0)))
        self.frame_id+=1
        sample=XYObservation(ring.center.copy(),pose.as_list(),self.frame_id,started,noise,
                             self.context,len(ring.holes),eligible and len(set(counts))==1)
        s.record('pick_xy_measurement',persist=False,iteration=iteration,epoch=self.epoch,
                 observation=asdict(sample),centers_uv=np.asarray(centers).tolist(),
                 image=frame.path,frame_timestamp=stamp)
        if noise>s.piece.pick_uv.stability_px:
            raise ServiceError('取件 XY 多帧孔心噪声超过稳定阈值')
        if self.previous is not None:
            previous,commanded=self.previous
            s.check_pose(after,commanded,xyz_tolerance=control.position_mm,angle_tolerance=control.arrival_deg)
            dq=np.array(sample.tcp[:2])-previous.tcp[:2]
            ds=np.array(sample.center)-previous.center
            predicted=self.estimator.J@dq
            control_residual=ds-self.matrix@dq
            s.record('pick_xy_prediction',persist=False,epoch=self.epoch,iteration=iteration,
                     before_frame=previous.frame_id,after_frame=sample.frame_id,actual_delta_xy_mm=dq.tolist(),
                     feature_delta_px=ds.tolist(),predicted_delta_px=predicted.tolist(),
                     prediction_residual_px=float(np.linalg.norm(ds-predicted)),
                     control_prediction_residual_px=float(np.linalg.norm(control_residual)))
            if np.linalg.norm(control_residual)>self.settings.max_residual_px:
                raise ServiceError('取件 XY 运动与视觉响应不一致，停止对中')
            if self.settings.mode!='fixed':
                audit=self.estimator.update(previous,sample,now=time.monotonic())
                if not audit['accepted']:
                    self.reasons[audit['reason']]+=1
                s.record('pick_xy_jacobian_update',persist=False,epoch=self.epoch,iteration=iteration,
                         mode=self.settings.mode,**audit)
            self.previous=None
        self.pending=sample
        # The feature and returned ring both use the LAST real frame, not a fused pseudo-image.
        return observation,self.matrix.copy()

    def moved(self,target):
        if self.pending is not None:
            self.previous=self.pending,target
        self.pending=None
