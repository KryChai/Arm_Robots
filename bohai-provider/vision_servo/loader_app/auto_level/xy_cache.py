"""Learned pickup XY state for the current process, keyed by workpoint geometry."""
from dataclasses import dataclass

import numpy as np

from loader_app.core.types import Pose
from loader_app.geometry import rotation_distance_deg


@dataclass(frozen=True)
class PickupXYState:
    pose: tuple[float, ...]
    depth_mm: float
    reference: np.ndarray
    jacobian: np.ndarray
    covariance: np.ndarray
    epoch: str
    focus: int | None = None


# Separate LoaderSession objects can represent successive visits in one process.
_pickup_states: dict[str, tuple[PickupXYState, ...]] = {}
_DEPTH_RELATIVE_TOLERANCE = .01


def pickup_xy_geometry(result):
    pose = np.asarray(result.get('levelled_pose'), dtype=float)
    translation = np.asarray(result.get('geometry', {}).get('t_CP_mm'), dtype=float)
    if (pose.shape == (6,) and np.isfinite(pose).all() and translation.shape == (3,)
            and np.isfinite(translation).all() and translation[2] > 0):
        return tuple(pose.tolist()), float(translation[2])
    return None


def find_pickup_xy_state(session, result):
    if session.level_config.xy_learning.mode == 'fixed':
        return None
    geometry = pickup_xy_geometry(result)
    if geometry is None:
        return None
    pose, depth = geometry
    control = session.level_config.control
    query = Pose.from_sequence(pose)
    matches = []
    for state in _pickup_states.get(session.fingerprint, ()):
        distance = float(np.linalg.norm(np.subtract(pose[:3], state.pose[:3])))
        if (state.focus == result.get('focus') and distance <= control.position_mm
                and rotation_distance_deg(query, Pose.from_sequence(state.pose)) <= control.arrival_deg
                and abs(depth - state.depth_mm) <= state.depth_mm * _DEPTH_RELATIVE_TOLERANCE):
            matches.append((distance, abs(depth - state.depth_mm), state))
    return min(matches, key=lambda match: match[:2])[2] if matches else None


def remember_pickup_xy_state(session, result, previous, estimator, epoch):
    geometry = pickup_xy_geometry(result)
    if geometry is None:
        return
    # Keep the original workpoint anchor even after several slightly different arrivals.
    pose, depth = geometry if previous is None else (previous.pose, previous.depth_mm)
    state = PickupXYState(pose, depth, estimator.reference.copy(), estimator.J.copy(),
                         estimator.P.copy(), epoch, focus=result.get('focus'))
    states = _pickup_states.get(session.fingerprint, ())
    _pickup_states[session.fingerprint] = (*[old for old in states if old is not previous], state)
