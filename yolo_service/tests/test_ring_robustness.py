"""Physical identity regressions independent of detector weights and real datasets."""
import cv2
import numpy as np
import pytest

from app.services.ring_geometry import robust_circle
from app.services.ring_tracking import RingByteTracker


def observations(angle=0, center=(300, 300), count=8):
    theta = np.arange(count) * (2 * np.pi / count) + np.deg2rad(angle + 10)
    points = np.asarray(center) + 120 * np.column_stack((np.cos(theta), np.sin(theta)))
    return [dict(kind='hole11', conf=.9, center_x=float(x), center_y=float(y),
                 x1=float(x-8), y1=float(y-8), x2=float(x+8), y2=float(y+8)) for x,y in points]


def physical_ids(holes, objects):
    visible = [h for h in holes if not h['missing']]
    ids = []
    for obj in objects:
        distances = [np.hypot(h['center_x']-obj['center_x'], h['center_y']-obj['center_y']) for h in visible]
        assert distances and min(distances) < 1e-6
        ids.append(visible[int(np.argmin(distances))]['hole_id'])
    return ids


def test_ransac_discards_an_off_ring_detection_before_initialization_and_updates():
    tracker = RingByteTracker()
    objects = observations()
    outlier = dict(objects[0], center_x=5., center_y=120., x1=0., x2=10., y1=110., y2=130., conf=.99)
    holes, bolts, circle = tracker.update_frame(objects + [outlier], 900, 700)
    before = physical_ids(holes, objects)
    assert circle['radius'] == pytest.approx(120)
    assert tracker.diagnostics['ring_outliers'] == 1
    moved = observations(angle=5, center=(500, 350))
    holes, bolts, circle = tracker.update_frame(moved + [outlier], 900, 700)
    assert physical_ids(holes, moved) == before
    assert len(tracker._slots) == 8


def test_full_template_never_creates_a_ninth_id_from_a_persistent_on_ring_false_positive():
    tracker = RingByteTracker()
    initial, _, _ = tracker.update_frame(observations(), 900, 700)
    before = physical_ids(initial, observations())
    false_point = observations(angle=22.5)[0]
    for _ in range(4):
        holes, _, _ = tracker.update_frame(observations() + [false_point], 900, 700)
        assert len(tracker._slots) == 8
        assert physical_ids(holes, observations()) == before


def test_symmetric_large_rotation_without_image_evidence_does_not_force_new_identity():
    tracker = RingByteTracker()
    tracker.update_frame(observations(), 900, 700)
    holes, _, circle = tracker.update_frame(observations(angle=22.5), 900, 700)
    assert not any(not h['missing'] for h in holes)
    assert circle is None
    assert len(tracker._slots) == 8


def test_texture_motion_preserves_physical_ids_across_large_rotations_and_translations():
    tracker = RingByteTracker()
    rng = np.random.default_rng(7)
    base = np.zeros((700, 900, 3), np.uint8)
    base[120:480, 120:480] = rng.integers(0, 255, (360, 360, 3), dtype=np.uint8)
    initial, _, _ = tracker.update_frame(observations(), 900, 700, image=base)
    expected = physical_ids(initial, observations())
    for angle in (25, 60, 105):
        matrix = cv2.getRotationMatrix2D((300, 300), -angle, 1)
        matrix[:, 2] += (160, 30)
        image = cv2.warpAffine(base, matrix, (900, 700))
        objects = observations(angle=angle, center=(460, 330))
        holes, _, circle = tracker.update_frame(objects, 900, 700, image=image)
        assert circle is not None
        assert tracker.diagnostics['pose_source'] == 'appearance'
        assert physical_ids(holes, objects) == expected
        assert len(tracker._slots) == 8
    tracker.reset()
    assert tracker._appearance is None and tracker._slots == []


def test_first_appearance_anchor_recovers_identity_after_an_untextured_gap():
    tracker = RingByteTracker()
    rng = np.random.default_rng(11)
    base = np.zeros((700, 900, 3), np.uint8)
    base[120:480, 120:480] = rng.integers(0, 255, (360, 360, 3), dtype=np.uint8)
    initial, _, _ = tracker.update_frame(observations(), 900, 700, image=base)
    expected = physical_ids(initial, observations())
    matrix = cv2.getRotationMatrix2D((300, 300), -25, 1)
    rotated = cv2.warpAffine(base, matrix, (900, 700))
    tracker.update_frame(observations(angle=25), 900, 700, image=rotated)
    tracker.update_frame(observations(angle=50), 900, 700, image=np.zeros_like(base))
    holes, _, _ = tracker.update_frame(observations(), 900, 700, image=base)
    assert physical_ids(holes, observations()) == expected
    assert len(tracker._motion_anchors) <= 4


@pytest.mark.parametrize('rotation', [0, 45])
def test_whole_slot_texture_alias_is_checked_against_physical_class_pattern(monkeypatch, rotation):
    """A false +45-degree image match must not relabel pure translation.

    Conversely, a real +45-degree move must remain recoverable. Check the
    identities at corresponding physical coordinates, not just output counts.
    """
    from app.services import ring_tracking

    tracker = RingByteTracker()
    rng = np.random.default_rng(23)
    image = rng.integers(0, 255, (700, 900, 3), dtype=np.uint8)
    bolts = {0, 1, 5, 7}

    def mixed(angle=0, center=(300, 300), visible=range(8)):
        objects = observations(angle=angle, center=center)
        for i in bolts:
            objects[i]['kind'] = 'bolt11'
        return [objects[i] for i in visible]

    first, _, _ = tracker.update_frame(mixed(), 900, 700, image=image)
    expected = physical_ids(first, [o for o in mixed() if o['kind'] == 'hole11'])
    # The motion estimator is deliberately fooled by repeated rim texture.
    angle = np.deg2rad(45)
    matrix = np.array([[np.cos(angle), -np.sin(angle), 0.],
                       [np.sin(angle), np.cos(angle), 0.]])
    destination = np.array([450., 330.])
    matrix[:, 2] = destination - matrix[:, :2] @ [300., 300.]
    monkeypatch.setattr(ring_tracking, 'estimate_motion', lambda *_: (matrix, 26))
    current = mixed(rotation, tuple(destination))
    holes, _, _ = tracker.update_frame(current, 900, 700, image=image)
    assert physical_ids(holes, [o for o in current if o['kind'] == 'hole11']) == expected
    if rotation == 0:
        assert tracker.diagnostics['appearance_class_conflict'] == 1
        assert tracker.diagnostics['pose_source'] == 'local_class_consistency'
    else:
        assert tracker.diagnostics['pose_source'] == 'appearance'
    assert len(tracker._slots) == 8


@pytest.mark.parametrize('points', [[], [[1, 2]], [[1, 2], [2, 3]], [[0, 0], [1, 1], [2, 2]], [[0, 0], [1, 2], [np.nan, 3]]])
def test_degenerate_geometry_has_no_invented_circle(points):
    circle, inliers = robust_circle(points)
    assert circle is None
    assert not inliers.any()
