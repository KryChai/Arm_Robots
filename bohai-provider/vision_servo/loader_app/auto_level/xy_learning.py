"""Stopped rectified-ring XY RLS (M2); no camera, SDK or motion commands."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class XYLearningSettings:
    mode: str = "online"  # fixed | shadow | online
    forgetting: float = .99
    initial_covariance: float = 25.
    min_motion_mm: float = .05
    max_pair_motion_mm: float = 1.2
    min_pixel_motion_px: float = 2.
    noise_sigmas: float = 3.
    max_residual_px: float = 30.
    max_age_s: float = 30.
    max_pair_interval_s: float = 60.
    max_condition: float = 100.
    min_singular: float = .01
    max_singular: float = 10000.
    max_relative_update: float = .3
    max_reference_change: float = .5

    def validate(self):
        if self.mode not in ("fixed", "shadow", "online"):
            raise ValueError("xy_learning.mode must be fixed, shadow or online")
        for key,value in vars(self).items():
            if key != "mode" and (isinstance(value,bool) or not isinstance(value,(int,float))
                                   or not np.isfinite(value) or value <= 0):
                raise ValueError(f"xy_learning.{key} must be finite and positive")
        if (self.forgetting > 1 or self.max_relative_update > 1 or self.max_reference_change > 1
                or self.min_motion_mm >= self.max_pair_motion_mm or self.max_condition < 1
                or self.min_singular >= self.max_singular):
            raise ValueError("invalid XY RLS bounds")
        return self


@dataclass(frozen=True)
class XYObservation:
    center: object
    tcp: object
    frame_id: int
    timestamp: float  # monotonic host time, not Unix frame time
    noise_px: float
    context: str
    hole_count: int
    pair_eligible: bool = True


class RLSXY:
    def __init__(self, initial_J, settings=None, *, position_mm=.1, angle_deg=.03):
        self.cfg=(settings or XYLearningSettings()).validate()
        if not np.isfinite([position_mm,angle_deg]).all() or min(position_mm,angle_deg)<=0:
            raise ValueError("invalid XY observation pose tolerances")
        self.position_mm,self.angle_deg=position_mm,angle_deg
        self.J=self.validate_matrix(initial_J)
        self.reference=self.J.copy()
        self.P=np.eye(2)*self.cfg.initial_covariance
        self.accepted=self.rejected=0

    def validate_matrix(self,matrix):
        J=np.asarray(matrix,dtype=float)
        if J.shape!=(2,2) or not np.isfinite(J).all():
            raise ValueError("XY Jacobian must be a finite 2x2 matrix")
        s=np.linalg.svd(J,compute_uv=False)
        if s[-1]<self.cfg.min_singular or s[0]>self.cfg.max_singular or s[0]/s[-1]>self.cfg.max_condition:
            raise ValueError("XY Jacobian scale/condition outside learning bounds")
        return J.copy()

    def update(self,before,after,*,now):
        cfg=self.cfg
        audit=dict(method="M2",J_before=self.J.tolist(),covariance_before=self.P.tolist(),
                   before_frame=before.frame_id,after_frame=after.frame_id)
        def finish(accepted,reason):
            if accepted:
                self.accepted+=1
            else:
                self.rejected+=1
            return dict(audit,accepted=accepted,reason=reason,J=self.J.tolist(),covariance=self.P.tolist(),
                        accepted_count=self.accepted,rejected_count=self.rejected,
                        condition=float(np.linalg.cond(self.J)))
        if cfg.mode=='fixed':
            return finish(False,'fixed')
        try:
            if before.context!=after.context:
                return finish(False,"context_changed")
            for sample in (before,after):
                if (type(sample.frame_id) is not int or not np.isfinite(sample.timestamp)
                        or not 0<=now-sample.timestamp<=cfg.max_age_s):
                    return finish(False,"stale_observation")
                if not np.isfinite(sample.noise_px) or sample.noise_px<0:
                    return finish(False,"invalid_noise")
            if (after.frame_id<=before.frame_id or not 0<after.timestamp-before.timestamp<=cfg.max_pair_interval_s):
                return finish(False,"unpaired_observations")
            if not before.pair_eligible or not after.pair_eligible:
                return finish(False,"observation_gap_or_hole_set")
            if before.hole_count!=after.hole_count:
                return finish(False,"hole_count_changed")
            qb,qa=(np.asarray(s.tcp,dtype=float) for s in (before,after))
            sb,sa=(np.asarray(s.center,dtype=float) for s in (before,after))
            if (qb.shape!=(6,) or qa.shape!=(6,) or sb.shape!=(2,) or sa.shape!=(2,)
                    or not np.isfinite(np.r_[qb,qa,sb,sa]).all()):
                return finish(False,"invalid_observation")
            if abs(qa[2]-qb[2])>self.position_mm:
                return finish(False,"height_changed")
            # Physical SO(3) compatibility is additionally checked by the runtime.
            # Component continuity is only a conservative extra learning gate.
            if np.max(np.abs((qa[3:]-qb[3:]+180)%360-180))>self.angle_deg:
                return finish(False,"orientation_changed")
            dq,ds=qa[:2]-qb[:2],sa-sb
            predicted=self.J@dq
            residual=ds-predicted
            audit.update(actual_delta_xy_mm=dq.tolist(),feature_delta_px=ds.tolist(),
                         predicted_delta_px=predicted.tolist(),prediction_residual_px=float(np.linalg.norm(residual)))
            if np.linalg.norm(dq)<cfg.min_motion_mm:
                return finish(False,"motion_too_small")
            if np.linalg.norm(dq)>cfg.max_pair_motion_mm:
                return finish(False,"outside_learning_range")
            threshold=max(cfg.min_pixel_motion_px,cfg.noise_sigmas*np.sqrt(2)*max(before.noise_px,after.noise_px))
            audit["pixel_motion_threshold"]=float(threshold)
            if np.linalg.norm(ds)<threshold:
                return finish(False,"visual_change_too_small")
            if np.linalg.norm(residual)>cfg.max_residual_px:
                return finish(False,"residual_outlier")
            prior=self.P/cfg.forgetting
            normalizer=1+float(dq@prior@dq)
            gain=prior@dq/normalizer
            candidate=self.J+np.outer(residual,gain)
            transform=np.eye(2)-np.outer(gain,dq)
            covariance=transform@prior@transform.T+np.outer(gain,gain)
            covariance=.5*(covariance+covariance.T)
            audit.update(J_candidate=candidate.tolist(),covariance_candidate=covariance.tolist(),rls_gain=gain.tolist())
            if not np.isfinite(covariance).all() or np.linalg.eigvalsh(covariance)[0]<=0:
                return finish(False,"invalid_covariance")
            if np.linalg.norm(candidate-self.J)>cfg.max_relative_update*np.linalg.norm(self.J):
                return finish(False,"update_too_large")
            candidate=self.validate_matrix(candidate)
            if (np.linalg.det(candidate)*np.linalg.det(self.reference)<=0
                    or any(candidate[:,i]@self.reference[:,i]<=0 for i in range(2))):
                return finish(False,"axis_direction_changed")
            if np.linalg.norm(candidate-self.reference)>cfg.max_reference_change*np.linalg.norm(self.reference):
                return finish(False,"reference_drift")
        except (ValueError,TypeError,OverflowError,np.linalg.LinAlgError) as exc:
            audit["validation_error"]=str(exc)
            return finish(False,"invalid_sample_or_matrix")
        self.J,self.P=candidate,covariance
        return finish(True,"updated")
