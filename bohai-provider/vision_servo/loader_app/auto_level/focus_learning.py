"""Learn a manual focus setting from the observed hole edges at a stationary workpoint."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

from loader_app.core.exceptions import CameraError, ServiceError
from loader_app.core.types import CameraKind, Pose
from loader_app.geometry import rotation_distance_deg
from parameters import auto_cam_level as P
from parameters.auto_cam_level import FOCUS_LEARNING
from .features_geometry import MeasurementError
from .focus_preview import FocusPreview


@dataclass(frozen=True)
class FocusSettings:
    search_radius: int = FOCUS_LEARNING['search_radius']
    coarse_step: int = FOCUS_LEARNING['coarse_step']
    fine_step: int = FOCUS_LEARNING['fine_step']
    samples: int = FOCUS_LEARNING['samples']
    settle_s: float = FOCUS_LEARNING['settle_s']
    min_gain: float = FOCUS_LEARNING['min_gain']
    max_shift_px: float = FOCUS_LEARNING['max_shift_px']
    coarse_rois: dict[str, list[int]] | None = None

    def validate(self, image_size=None):
        steps = (self.search_radius, self.coarse_step, self.fine_step)
        if (any(type(value) is not int or value < 1 for value in steps)
                or not self.fine_step <= self.coarse_step <= self.search_radius <= 128
                or self.coarse_step % self.fine_step or self.search_radius % self.fine_step
                or self.search_radius // self.coarse_step > 16
                or self.coarse_step // self.fine_step > 16):
            raise ValueError('focus_learning 的搜索范围和步长无效')
        if type(self.samples) is not int or not 3 <= self.samples <= 9:
            raise ValueError('focus_learning.samples 必须为 3~9 的整数')
        for name, low, high in (('settle_s', 0., 2.), ('min_gain', 0., 1.), ('max_shift_px', .01, 5.)):
            value = getattr(self, name)
            if type(value) not in (int, float) or not low <= value <= high:
                raise ValueError(f'focus_learning.{name} 必须在 {low}~{high} 内')
        if self.coarse_rois is not None:
            workpoints = {'pick_level', 'pick_xy', 'place_level', 'place_xy'}
            if not isinstance(self.coarse_rois, dict) or set(self.coarse_rois) - workpoints:
                raise ValueError('focus_learning.coarse_rois 包含无效观察位')
            for workpoint, roi in self.coarse_rois.items():
                if (not isinstance(roi, list) or len(roi) != 4
                        or any(type(value) is not int for value in roi)):
                    raise ValueError(f'{workpoint} 的粗扫 ROI 必须为整数 [x, y, 宽, 高]')
                x, y, width, height = roi
                if min(x, y) < 0 or min(width, height) < 8:
                    raise ValueError(f'{workpoint} 的粗扫 ROI 必须至少为 8×8')
                if image_size is not None and (x+width > image_size[0] or y+height > image_size[1]):
                    raise ValueError(f'{workpoint} 的粗扫 ROI 超出原图范围')
        return self


def _same_pose(values, pose, position_mm, angle_deg):
    values = np.asarray(values, dtype=float)
    return (values.shape == (6,) and np.isfinite(values).all()
            and np.linalg.norm(values[:3] - pose.as_list()[:3]) <= position_mm
            and rotation_distance_deg(pose, Pose.from_sequence(values)) <= angle_deg)


def _cached_record(path, pose, control):
    try:
        record = json.loads(path.read_text(encoding='utf-8'))
        value = record['focus']
        if (record['version'] in (1, 2) and type(value) is int and 0 <= value <= 1023
                and _same_pose(record['pose'], pose, control.position_mm, control.arrival_deg)):
            return record
    except (OSError, KeyError, TypeError, IndexError, ValueError):
        return None
    return None


def _trusted_reference(cached, session, cfg, pose, anchor, workpoint, count):
    if not cached:
        return None
    try:
        points = np.asarray(cached['reference_points'], dtype=float)
        if (cached['version'] == 2 and cached['geometry_verified'] is True
                and cached['fingerprint'] == session.fingerprint
                and cached['workpoint'] == workpoint
                and cached['camera_id'] == cfg.data['camera_id'] and cached['anchor_focus'] == anchor
                and points.shape == (count, 2) and np.isfinite(points).all()
                and (points >= 0).all() and (points < cfg.camera.image_size).all()
                and _same_pose(cached['reference_pose'], pose, cfg.control.position_mm, cfg.control.arrival_deg)):
            return points
    except (KeyError, TypeError, ValueError):
        pass
    return None


def _write_focus(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.stem, suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _hole_regions(points, payload, size):
    width, height = size
    for (u, v), hole in zip(points, payload['data']['holes'], strict=True):
        radius = max(4, int(np.ceil(1.25 * float(hole['ellipse']['semi_major_axis_px']))))
        x, y = round(u), round(v)
        yield np.s_[max(0, y-radius):min(height, y+radius+1), max(0, x-radius):min(width, x+radius+1)]


def _sharpness(image, regions):
    scores = []
    for region in regions:
        crop = image[region]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        scores.append(float(np.mean(dx*dx + dy*dy)))
    return float(np.median(scores))


def _max_hole_shift(reference, candidate):
    if reference.shape != candidate.shape or len(reference) == 0:
        return float('inf')
    distances = np.linalg.norm(reference[:, None] - candidate[None, :], axis=2)
    indices = np.argmin(distances, axis=1)
    if len(np.unique(indices)) != len(reference):
        return float('inf')
    return float(distances[np.arange(len(reference)), indices].max())


class _FocusSearch:
    """Share fresh captures and rejected settings across coarse and edge scoring."""

    def __init__(self, context, camera, client, options, preview):
        self.context, self.camera, self.client, self.options = context, camera, client, options
        self.preview = preview
        self.observations = {}
        self.rejected = {}
        self.unsupported = set()

    def set_focus(self, value):
        self.context.raise_if_cancelled()
        if value in self.unsupported:
            return False
        try:
            self.camera.set_manual_focus(value)
        except CameraError as exc:
            self.unsupported.add(value)
            self.rejected[value] = str(exc)
            return False
        self.context.wait(self.options.settle_s)
        return True

    def observe(self, value):
        self.context.raise_if_cancelled()
        if value not in self.observations:
            self.observations[value] = None
            if self.set_focus(value):
                frame = self.camera.capture(save=False)
                self.preview.update(frame.image, 'Detecting ring', value)
                try:
                    points, _, payload = self.client.detect(frame.image)
                    self.observations[value] = (points, payload)
                except MeasurementError as exc:
                    self.rejected[value] = str(exc)
                    self.preview.update(frame.image, 'Ring unavailable', value)
                else:
                    self.preview.update(frame.image, 'Ring detected', value, points=points)
        return self.observations[value]

    def measure(self, values, regions, scores, phase):
        for value in dict.fromkeys(values):
            if value in scores or not self.set_focus(value):
                continue
            samples = []
            for image in self.camera.focus_samples(self.options.samples):
                self.context.raise_if_cancelled()
                samples.append(_sharpness(image, regions))
                best = max(scores, key=scores.get) if scores else None
                self.preview.update(image, phase, value, regions=regions, score=samples[-1], best=best)
            scores[value] = float(np.median(samples))
            self.preview.update(image, f'{phase}: sampled', value, regions=regions,
                                score=scores[value], best=max(scores, key=scores.get))

    def accepts(self, value, reference):
        observation = self.observe(value)
        if observation is None:
            return False
        if reference is not None:
            shift = _max_hole_shift(reference, observation[0])
            if shift > self.options.max_shift_px:
                self.rejected[value] = f'孔心偏移 {shift:.3f}px 超出限制'
                return False
        return True


def _scan(runtime, camera, client, anchor, cached, workpoint, pose, preview):
    cfg, session = runtime.cfg, runtime.session
    options = cfg.focus_learning
    search = _FocusSearch(session.context, camera, client, options, preview)
    radius, coarse, fine = options.search_radius, options.coarse_step, options.fine_step
    low, high = max(0, anchor-radius), min(1023, anchor+radius)
    initial = []
    if cached is not None and low <= cached['focus'] <= high:
        initial.append(cached['focus'])
        search.observe(cached['focus'])
    initial.append(anchor)
    anchor_observation = search.observe(anchor)
    reference = _trusted_reference(cached, session, cfg, pose, anchor, workpoint, client.count)
    reference_pose = cached['reference_pose'] if reference is not None else None
    reference_source = 'saved' if reference is not None else None
    if anchor_observation is not None:
        reference, reference_pose = anchor_observation[0], pose.as_list()
        reference_source = 'anchor'

    seed = next((value for value in initial if search.accepts(value, reference)), None)
    grid = list(initial)
    for offset in dict.fromkeys([*range(coarse, radius+1, coarse), radius]):
        grid.extend(value for value in (anchor-offset, anchor+offset) if low <= value <= high)

    def neighbors(value):
        return [value+delta for delta in range(-coarse, coarse+1, fine) if low <= value+delta <= high]

    coarse_scores = {}
    width, height = cfg.camera.image_size
    roi = (options.coarse_rois or {}).get(workpoint, [width//8, height//8, 3*width//4, 3*height//4])
    if seed is None:
        x, y, w, h = roi
        regions = (np.s_[y:y+h, x:x+w],)
        search.measure(grid, regions, coarse_scores, 'Coarse search')
        if not coarse_scores:
            raise CameraError('相机未确认任何可用的对焦档位，请核对对焦范围和步长')
        # Refine two image-score peaks before spending requests on hole detection.
        peaks = sorted(coarse_scores, key=coarse_scores.get, reverse=True)[:2]
        for peak in peaks:
            search.measure(neighbors(peak), regions, coarse_scores, 'Coarse search')
        shortlist = sorted((value for value in coarse_scores if value not in search.observations),
                           key=coarse_scores.get, reverse=True)[:5]
        seed = next((value for value in shortlist
                     if coarse_scores[value] > 0 and search.accepts(value, reference)), None)
        if seed is None:
            raise ServiceError('固定区域搜索后未取得可用完整孔环，请核对粗扫 ROI、对焦范围和照明')

    regions = tuple(_hole_regions(*search.observations[seed], cfg.camera.image_size))
    scores = {}
    search.measure([seed, *grid], regions, scores, 'Hole edge search')
    if seed not in scores or len(scores) < 2:
        raise CameraError('相机未确认足够的对焦档位，请核对对焦范围和步长')
    peak = max(scores, key=scores.get)
    search.measure([*neighbors(seed), *neighbors(peak)], regions, scores, 'Hole edge search')
    baseline = anchor if anchor_observation is not None and anchor in scores else seed
    if scores[baseline] <= 0:
        raise ServiceError('对焦评分区域缺少可用边缘')
    winner = baseline
    for value in sorted(scores, key=scores.get, reverse=True):
        if scores[value] <= scores[baseline]*(1+options.min_gain):
            break
        if search.accepts(value, reference):
            winner = value
            break

    # A fresh final frame verifies the actual setting and supplies the saved photo.
    camera.set_manual_focus(winner)
    session.context.wait(options.settle_s)
    session.context.raise_if_cancelled()
    frame = camera.capture(save=False)
    preview.update(frame.image, 'Verifying final focus', winner, regions=regions, score=scores[winner])
    points, _, _ = client.detect(frame.image)
    shift = _max_hole_shift(reference, points) if reference is not None else None
    if shift is not None and shift > options.max_shift_px:
        raise ServiceError('最终对焦照片的孔心偏移超出限制')
    phase = 'Verified' if reference is not None else 'Reference required'
    preview.update(frame.image, phase, winner, regions=regions, score=scores[winner], points=points)
    return dict(focus=winner, score=scores[winner], anchor_focus=anchor, anchor_score=scores.get(anchor),
                max_hole_shift_px=shift, scores=scores, coarse_scores=coarse_scores, coarse_roi=roi,
                rejected=search.rejected, geometry_verified=reference is not None,
                reference_source=reference_source, reference_pose=reference_pose,
                reference_points=reference.tolist() if reference is not None else None,
                points_uv=points.tolist()), frame


def learn_focus(runtime, robot, workpoint, client):
    session, cfg = runtime.session, runtime.cfg
    if session.context.is_virtual or cfg.focus_learning is None:
        return
    context = session.context
    context.raise_if_cancelled()
    before = Pose.from_sequence(robot.get_tcp_pose().as_list())
    runtime.check_tool(robot)
    camera = context.get_camera(CameraKind.USB, image_size=cfg.camera.image_size)
    anchor = context.settings.usb_camera.focus
    path = context.settings.workspace / 'focus_learning' / session.fingerprint / f'{workpoint}.json'
    control = cfg.control
    cached = _cached_record(path, before, control)
    preview = FocusPreview(session, workpoint, enabled=P.FOCUS_LIVE_VIEW)
    try:
        result, frame = _scan(runtime, camera, client, anchor, cached, workpoint, before, preview)
        context.raise_if_cancelled()
        session.check_pose(robot.get_tcp_pose(), before, xyz_tolerance=control.position_mm,
                           angle_tolerance=control.arrival_deg)
        runtime.check_tool(robot)
        result.update(version=2, workpoint=workpoint, pose=before.as_list(),
                      cached_focus=cached['focus'] if cached else None,
                      fingerprint=session.fingerprint, camera_id=cfg.data['camera_id'])
        result['image'] = str(session.save_image(frame, f'focus_{workpoint}'))
        if not result['geometry_verified']:
            candidate_path = path.with_suffix('.candidate.json')
            _write_focus(candidate_path, result)
            session.record('focus_reference_required', update_pose=False, focus_file=str(candidate_path), **result)
            raise ServiceError(f'已找到清晰档位 {result["focus"]}，缺少同一观察位的可信孔心参考。'
                               f'候选和照片已保存至 {candidate_path}，请确认相机标定后使用新会话继续')
        _write_focus(path, result)
    except BaseException as exc:
        preview.stopped()
        try:
            camera.set_manual_focus(anchor)
        except CameraError as restore_error:
            exc.add_note(f'恢复标定对焦档位失败: {restore_error}')
        raise
    session.data.setdefault('focus_workpoints', {})[workpoint] = result['focus']
    session.record('focus_learned', update_pose=False, focus_file=str(path), **result)
