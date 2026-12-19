"""Align the workpiece ring before ByteTrack and keep a session-local slot template."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from itertools import permutations
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.core.timing import StageTimings
from app.services.ring_geometry import robust_circle
from app.services.ring_motion import describe_ring, estimate_motion
from app.services.tracking import TrackerRegistry

LOW_CONF = 0.1
TRACK_BUFFER = 3
MAX_ROTATION = np.deg2rad(15)
BOX_KEYS = ("x1", "y1", "x2", "y2")


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _angles(points, center):
    delta = points - center
    return np.arctan2(delta[:, 1], delta[:, 0])


def _centers(objects):
    return np.array([(obj["center_x"], obj["center_y"]) for obj in objects]).reshape(-1, 2)


def _gated_assignment(distances, limit):
    """Prefer more valid matches, then minimize their total distance."""
    n_slots, n_detections = distances.shape
    unmatched = (n_slots + 1) * limit
    costs = np.full((n_slots, n_detections + n_slots), unmatched)
    costs[:, :n_detections] = np.where(distances <= limit, distances, 2 * unmatched)
    slots, detections = linear_sum_assignment(costs)
    keep = detections < n_detections
    return slots[keep], detections[keep]


def _rotate(points, angle):
    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[c, s], [-s, c]])


@dataclass(frozen=True)
class _Pose:
    center: np.ndarray
    radius: float
    angle: float = 0.0

    def to_reference(self, points, reference):
        return reference.center + _rotate(points - self.center, -self.angle) * (
            reference.radius / self.radius
        )


class _Detections:
    """The NumPy subset of Ultralytics Boxes used by BYTETracker.update."""

    def __init__(self, xywh, conf):
        self.xywh = xywh
        self.conf = conf
        # Physical positions share one association class. Use the original detection's kind on output.
        self.cls = np.zeros(len(conf), dtype=np.float32)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, index):
        return _Detections(self.xywh[index], self.conf[index])


class RingByteTracker:
    def __init__(self):
        from app.services.timed_byte_tracker import TimedByteTracker

        self.request_lock = asyncio.Lock()
        self._tracker = TimedByteTracker(SimpleNamespace(
            track_high_thresh=0.5, track_low_thresh=LOW_CONF, new_track_thresh=0.5,
            track_buffer=TRACK_BUFFER, match_thresh=0.8, fuse_score=False,
        ))
        self._reference: _Pose | None = None
        self._pose: _Pose | None = None
        self._slots: list[np.ndarray] = []
        self._slot_votes: list[np.ndarray] = []
        self._last_seen: dict[int, tuple[int, dict]] = {}
        self._appearance = None
        self._pending_appearance = None
        self._motion_anchors = []
        self.diagnostics = {}

    def reset(self):
        self._tracker.reset()
        self._reference = self._pose = None
        self._slots.clear()
        self._slot_votes.clear()
        self._last_seen.clear()
        self._appearance = self._pending_appearance = None
        self._motion_anchors.clear()
        self.diagnostics = {}

    def _fit_pose(self, strong, slots, timings, image=None, kinds=None):
        with timings.measure("pose_circle_fit_ms"):
            circle, inliers = robust_circle(strong)
        self.diagnostics = {"ring_inliers": int(inliers.sum()), "ring_outliers": int(len(strong) - inliers.sum()),
                            "motion_inliers": 0, "pose_source": "unconfirmed", "appearance_class_conflict": 0}
        cx, cy, radius = circle if circle is not None else (None, None, None)
        self._pending_appearance = None
        motion_pose = None
        if image is not None and (circle is not None or self._pose is not None):
            center = circle[:2] if circle is not None else self._pose.center
            size = radius if radius is not None else self._pose.radius
            with timings.measure("appearance_ms"):
                self._pending_appearance = describe_ring(image, center, size)
            with timings.measure("motion_estimate_ms"):
                best_count = 0
                for appearance, anchor_pose in self._motion_anchors:
                    motion, count = estimate_motion(appearance, self._pending_appearance)
                    self.diagnostics["motion_inliers"] = max(self.diagnostics["motion_inliers"], count)
                    if motion is None or count <= best_count:
                        continue
                    scale = float(np.hypot(motion[0, 0], motion[1, 0]))
                    moved_center = motion[:, :2] @ anchor_pose.center + motion[:, 2]
                    moved_radius = anchor_pose.radius * scale
                    # Texture must agree with the independently detected ring geometry.
                    if circle is None or (np.linalg.norm(moved_center - circle[:2]) < .15 * radius
                                          and .85 < moved_radius / radius < 1.15):
                        motion_pose = _Pose(moved_center, moved_radius,
                            float(_wrap(anchor_pose.angle + np.arctan2(motion[1, 0], motion[0, 0]))))
                        best_count = count
        if circle is not None:
            strong = strong[inliers]
            if kinds is not None:
                kinds = kinds[inliers]
        if self._reference is None:
            self.diagnostics["pose_source"] = "initial" if cx is not None else "unconfirmed"
            return _Pose(np.array([cx, cy]), radius) if cx is not None else None

        with timings.measure("rotation_gate_ms"):
            reference_angles = _angles(slots, self._reference.center)
            spacing = np.abs(_wrap(reference_angles[:, None] - reference_angles))
            np.fill_diagonal(spacing, np.inf)
            gate = min(MAX_ROTATION, 0.45 * spacing.min())
        if gate <= 0:
            return None
        if cx is None:
            # Sparse observations cannot estimate a circle. Checked image motion can
            # still locate an existing slot; never create a new slot from this path.
            if motion_pose is not None and len(strong):
                aligned = motion_pose.to_reference(strong, self._reference)
                distances = np.linalg.norm(slots[:, None, :] - aligned, axis=2)
                i, _ = _gated_assignment(distances, .08 * self._reference.radius)
                if len(i) == len(strong):
                    self.diagnostics["pose_source"] = "appearance_sparse"
                    return motion_pose
            if len(strong) == 2:
                with timings.measure("two_point_pose_ms"):
                    return self._two_point_pose(strong, slots, gate)
            return None

        with timings.measure("polar_match_ms"):
            center = np.array([cx, cy])
            required = max(2, (min(len(slots), len(strong)) + 1) // 2)
            if not 0.5 <= radius / self._pose.radius <= 2.0:
                return None

            def candidate(prior_angle):
                residual = _wrap(_angles(strong, center) - reference_angles[:, None] - prior_angle)
                i, j = _gated_assignment(np.abs(residual), gate)
                if len(i) < required:
                    return None
                offsets = residual[i, j]
                coherent = np.abs(offsets - np.median(offsets)) <= min(gate, np.deg2rad(5))
                if coherent.sum() < required:
                    return None
                angle = float(_wrap(prior_angle + np.median(offsets[coherent])))
                agreements = conflicts = 0
                if kinds is not None:
                    for slot, observation in zip(i[coherent], j[coherent]):
                        votes = self._slot_votes[slot]
                        # Unknown/unstable class histories cannot cast identity votes.
                        if votes.sum() and abs(votes[0] - votes[1]) >= .2 * votes.sum():
                            if bool(votes[1] > votes[0]) == bool(kinds[observation]):
                                agreements += 1
                            else:
                                conflicts += 1
                return _Pose(center, radius, angle), agreements, conflicts

            local = candidate(self._pose.angle)
            appearance = candidate(motion_pose.angle) if motion_pose is not None else None
            chosen, source = (appearance, "appearance") if appearance is not None else (local, "local")
            # A circular rim is invariant under a whole-slot rotation. Texture may
            # therefore fit the circle perfectly while permuting physical IDs.
            # Compare both feasible assignments before committing either state.
            if local is not None and appearance is not None:
                different_phase = abs(_wrap(local[0].angle - appearance[0].angle)) > MAX_ROTATION
                if (different_phase and local[1] >= required
                        and appearance[2] >= local[2] + 2 and local[1] > appearance[1]):
                    chosen, source = local, "local_class_consistency"
                    self.diagnostics["appearance_class_conflict"] = 1
            if chosen is None:
                return None
            self.diagnostics["pose_source"] = source
            self.diagnostics["class_agreements"] = chosen[1]
            self.diagnostics["class_conflicts"] = chosen[2]
            return chosen[0]

    def _two_point_pose(self, strong, slots, gate):
        """Use the last pose to disambiguate the chord when only two strong points remain."""
        observed = strong[1] - strong[0]
        observed_length = np.linalg.norm(observed)
        candidates = []
        for a, b in permutations(slots, 2):
            chord = b - a
            length = np.linalg.norm(chord)
            if length == 0:
                continue
            scale = observed_length / length
            radius = self._reference.radius * scale
            if not 0.8 <= radius / self._pose.radius <= 1.25:
                continue
            angle = _wrap(np.arctan2(observed[1], observed[0]) - np.arctan2(chord[1], chord[0]))
            rotation = abs(_wrap(angle - self._pose.angle))
            if rotation <= gate:
                center = strong[0] - _rotate(a - self._reference.center, angle) * scale
                cost = rotation + abs(np.log(radius / self._pose.radius))
                candidates.append((cost, _Pose(center, radius, float(angle))))

        candidates.sort(key=lambda candidate: candidate[0])
        if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.01):
            return None
        return candidates[0][1]

    @staticmethod
    def _slot_limit(reference, sizes):
        if reference is not None:
            return 0.12 * reference.radius
        # Sparse startup has no valid ring yet. Match only near the original detection boxes.
        return max(1.0, float(np.median(sizes)) / 2.0) if len(sizes) else 1.0

    def update_frame(
        self, objects, image_w, image_h, conf=0.5, *, bolt_kind="bolt11", timings: StageTimings | None = None,
        image: np.ndarray | None = None,
    ):
        # Keep the initial ByteTrack frame for the first frame with strong detections.
        if not self._slots and not any(obj["conf"] >= conf for obj in objects):
            return [], [], None

        if timings is None:
            timings = StageTimings()
        with timings.measure("track_prepare_ms"):
            points = _centers(objects)
            scores = np.array([obj["conf"] for obj in objects])
            slots = np.array(self._slots).reshape(-1, 2)
            strong = points[scores >= conf]
            kinds = np.array([obj["kind"] == bolt_kind for obj in objects])[scores >= conf]
        fitted_pose = self._fit_pose(strong, slots, timings, image, kinds)
        reference = self._reference or fitted_pose
        pose = fitted_pose or self._pose

        # Keep off-ring false positives out of both ByteTrack and the slot template.
        if fitted_pose is not None and len(strong) >= 3:
            keep = np.abs(np.linalg.norm(points - fitted_pose.center, axis=1) - fitted_pose.radius) <= max(4., .04 * fitted_pose.radius)
            objects = [obj for obj, accepted in zip(objects, keep) if accepted]
            points, scores = points[keep], scores[keep]

        with timings.measure("box_alignment_ms"):
            image_center = np.array([image_w / 2, image_h / 2])
            center = pose.center if pose is not None else image_center
            order = np.argsort(_angles(points, center) % (2 * np.pi), kind="stable")
            points, scores = points[order], scores[order]
            boxes = np.array([[objects[i][key] for key in BOX_KEYS] for i in order]).reshape(-1, 4)
            sizes = boxes[:, 2:] - boxes[:, :2]
            if pose is not None:
                # Enclose the rotated rectangle in an axis-aligned box.
                c, s = abs(np.cos(pose.angle)), abs(np.sin(pose.angle))
                sizes = sizes @ np.array([[c, s], [s, c]]) * (reference.radius / pose.radius)
                aligned = pose.to_reference(points, reference)
            else:
                aligned = points

        with timings.measure("template_gate_ms"):
            limit = self._slot_limit(reference, sizes)
            distances = np.linalg.norm(slots[:, None, :] - aligned, axis=2)
            max_slots = 12 if bolt_kind == "bolt7" else 8
            can_add_slot = (fitted_pose is not None or self._reference is None) and len(self._slots) < max_slots
            # If the pose could not be refreshed, use the last one only around known slots.
            use = np.arange(len(order)) if can_add_slot else np.flatnonzero((distances <= limit).any(axis=0))

        with timings.measure("bytetrack_ms"):
            xywh = np.column_stack((aligned, sizes)).astype(np.float32)
            args = self._tracker.args
            args.track_high_thresh = args.new_track_thresh = conf
            args.track_low_thresh = min(LOW_CONF, conf)
            tracks = self._tracker.update(_Detections(xywh[use], scores[use]), timings=timings)
            frame = self._tracker.frame_id
            # Ultralytics leaves tracks removed this frame in its lost pool until the next update.
            self._tracker.lost_stracks = [track for track in self._tracker.lost_stracks
                                          if frame - track.end_frame <= TRACK_BUFFER]
            active = np.array([use[int(track[-1])] for track in tracks], dtype=int)

        # ByteTrack accepts observations. One-to-one assignment to the fixed template
        # gives each accepted observation its public ID, even after a new internal track.
        with timings.measure("template_match_ms"):
            framed = []
            for high in (True, False):
                candidates = active[(scores[active] >= conf) == high]
                taken = {slot for slot, _ in framed}
                available = np.array([i for i in range(len(slots)) if i not in taken], dtype=int)
                i, j = _gated_assignment(distances[np.ix_(available, candidates)], limit)
                framed.extend(zip(available[i], candidates[j]))
                if high and can_add_slot:
                    unmatched = candidates[~(distances[:, candidates] <= limit).any(axis=0)]
                    for col in sorted(unmatched):
                        if len(self._slots) >= max_slots:
                            break
                        if all(np.linalg.norm(p - aligned[col]) > limit for p in self._slots):
                            framed.append((len(self._slots), col))
                            self._slots.append(aligned[col].copy())
                            self._slot_votes.append(np.zeros(2))

            # Freeze the reference once enough confirmed template points can support a new pose.
            if fitted_pose is not None and len(self._slots) >= 3:
                self._reference, self._pose = reference, fitted_pose
                self._appearance = self._pending_appearance
                # Preserve the first keyframe for return-to-view relocalization.
                # Only independently anchored poses may establish new keyframes.
                if (self._appearance is not None and self._appearance.descriptors is not None
                        and self.diagnostics["pose_source"] in ("initial", "appearance", "appearance_sparse")):
                    if not self._motion_anchors:
                        self._motion_anchors.append((self._appearance, fitted_pose))
                    elif len(self._motion_anchors) == 1:
                        self._motion_anchors.append((self._appearance, fitted_pose))
                    else:
                        # First + recent + one diverse viewpoint; memory stays bounded.
                        if abs(_wrap(self._motion_anchors[-1][1].angle - fitted_pose.angle)) > np.deg2rad(20):
                            if len(self._motion_anchors) >= 4:
                                self._motion_anchors.pop(1)
                            self._motion_anchors.append((self._appearance, fitted_pose))
                        else:
                            self._motion_anchors[-1] = self._appearance, fitted_pose
            self.diagnostics["template_slots"] = len(self._slots)
            self.diagnostics["template_locked"] = len(self._slots) >= max_slots

        with timings.measure("response_circle_fit_ms"):
            fitted_circle, _ = robust_circle([points[col] for _, col in framed])
            cx, cy, radius = fitted_circle if fitted_circle is not None else (None, None, None)
            circle = None if cx is None else {"circle_center_x": cx, "circle_center_y": cy, "radius": radius}
        with timings.measure("track_output_ms"):
            angles = _angles(points, (cx, cy) if circle else center) % (2 * np.pi)
            for slot, col in framed:
                obj = objects[order[col]]
                if scores[col] >= conf:
                    votes = self._slot_votes[slot]
                    votes *= .8
                    votes[int(obj["kind"] == bolt_kind)] += float(scores[col])
                kind = "bolt" if obj["kind"] == bolt_kind else "hole"
                x, y = points[col]
                self._last_seen[slot] = frame, kind, {
                    "conf": round(float(scores[col]), 3),
                    "center_x": float(x), "center_y": float(y),
                    "angle_deg": round(float(np.rad2deg(angles[col])), 2),
                }

            self._last_seen = {slot: last for slot, last in self._last_seen.items()
                               if frame - last[0] <= TRACK_BUFFER}
            holes, bolts = [], []
            for slot, (seen, kind, item) in sorted(self._last_seen.items()):
                key = "bolt_id" if kind == "bolt" else "hole_id"
                tracked = {key: int(slot + 1), "kind": kind, **item, "missing": seen != frame}
                (bolts if kind == "bolt" else holes).append(tracked)
            if circle is None:
                for tracked in (holes, bolts):
                    visible = [item for item in tracked if not item["missing"]]
                    if visible:
                        tracked[:] = [min(visible, key=lambda h: (
                            (h["center_x"] - image_center[0]) ** 2
                            + (h["center_y"] - image_center[1]) ** 2
                        ))]
        return holes, bolts, circle


ring_tracker_registry = TrackerRegistry(RingByteTracker)
