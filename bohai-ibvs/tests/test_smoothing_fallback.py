"""Opt-in smoothing exception, stationary confirmation and CLI; no hardware."""
import copy
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from circle_center_servo import (
    CircleMeasurementError, CircleServoSettings, run_fine_alignment, select_circle,
)
from test_circle_center_servo import hole, payload


def review(center=(1930., 1080.)):
    result = hole(center=center, status="review")
    result['fit_quality'].update(
        flags=['smoothing_sensitive'], rmse_px=1.5, relative_rmse_radius=1.5 / 90.,
        angular_coverage=1., inlier_fraction=.96, scale_center_shift_px=1.7,
        candidate_center_spread_px=.02, bbox_jitter_max_center_shift_px=.02,
        ellipse_axis_ratio=.99, perturbations=[
            dict(dx=dx, dy=dy, center_shift_px=.02, reason='')
            for dx, dy in [(-3, 0), (3, 0), (0, -3), (0, 3)]])
    return result


class QualityPolicyTests(unittest.TestCase):
    def setUp(self):
        self.settings = CircleServoSettings(allow_smoothing_sensitive=True)

    def select(self, result, settings=None):
        return select_circle(payload(result), (3840, 2160), (1920., 1080.),
                             settings or self.settings, .5)

    def test_strict_default_rejects_and_opt_in_preserves_server_verdict(self):
        result = review()
        original = copy.deepcopy(result)
        with self.assertRaises(CircleMeasurementError):
            self.select(result, CircleServoSettings())
        selected = self.select(result)
        self.assertEqual(selected['client_quality_policy'], 'smoothing_sensitive')
        self.assertEqual(selected['status'], 'review')
        self.assertFalse(selected['fit_quality']['valid'])
        self.assertEqual(result, original)

    def test_exception_never_accepts_other_flags_or_failed_status(self):
        for key, value in [('flags', ['smoothing_sensitive', 'bbox_sensitive']),
                           ('flags', ['bbox_sensitive']), ('valid', True),
                           ('stability_checked', False)]:
            result = review()
            result['fit_quality'][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(CircleMeasurementError):
                self.select(result)
        result = review()
        result['status'] = 'failed'
        with self.assertRaises(CircleMeasurementError):
            self.select(result)

    def test_every_required_metric_must_be_finite_present_and_within_bounds(self):
        bad_values = dict(scale_center_shift_px=2.001, rmse_px=-.1,
                          relative_rmse_radius=.021, angular_coverage=.84,
                          inlier_fraction=.64, candidate_center_spread_px=1.01,
                          bbox_jitter_max_center_shift_px=1.01, ellipse_axis_ratio=.94)
        for key, bad in bad_values.items():
            for value in [bad, None, float('nan'), float('inf'), True]:
                result = review()
                result['fit_quality'][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(CircleMeasurementError):
                    self.select(result)
        result = review()
        result['fit_quality']['scale_center_shift_px'] = 2.
        self.select(result)
        with self.assertRaises(CircleMeasurementError):
            self.select(result, replace(self.settings, smoothing_max_shift_px=1.8))

    def test_circularity_uses_two_percent_of_radius(self):
        result = review()
        result["circle"].update(radius=150., diameter=300.)
        result["fit_quality"].update(rmse_px=3., relative_rmse_radius=.02)
        self.assertEqual(self.select(result)["client_quality_policy"], "smoothing_sensitive")

        result["circle"].update(radius=50., diameter=100.)
        result["fit_quality"].update(rmse_px=1.1, relative_rmse_radius=.022)
        with self.assertRaises(CircleMeasurementError):
            self.select(result)

    def test_perturbations_and_relative_residual_must_be_consistent(self):
        for change in ['missing', 'failed', 'duplicate', 'inconsistent', 'relative']:
            result = review()
            quality = result['fit_quality']
            if change == 'missing':
                quality['perturbations'].pop()
            elif change == 'failed':
                quality['perturbations'][0]['reason'] = 'failed'
            elif change == 'duplicate':
                quality['perturbations'][0]['dx'] = 3
            elif change == 'inconsistent':
                quality['bbox_jitter_max_center_shift_px'] = .01
            else:
                quality['relative_rmse_radius'] = .001
            with self.subTest(change=change), self.assertRaises(CircleMeasurementError):
                self.select(result)

    def test_option_validation(self):
        for options in [dict(allow_smoothing_sensitive=1), dict(smoothing_max_shift_px=3.),
                        dict(smoothing_max_shift_px=1.), dict(smoothing_confirmation_frames=2),
                        dict(smoothing_confirmation_frames=3.5)]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                CircleServoSettings(**options).validate()


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.settings = CircleServoSettings(allow_smoothing_sensitive=True, max_iterations=6)
        self.pose = np.array([100., 200., 141.24, 90., 0., 90.])
        self.calls = 0
        self.moves_at = []
        self.events = []

    def run_loop(self, responses):
        sequence = iter(responses)
        def measure(hint):
            self.calls += 1
            result = next(sequence)
            if isinstance(result, Exception):
                raise result
            return result
        def move(target):
            self.moves_at.append(self.calls)
            self.pose[:] = target
        return run_fine_alignment((1920., 1080.), measure=measure,
            get_pose=lambda: self.pose.copy(), move=move, jacobian=np.diag([-20., 20.]),
            target_uv=(1920., 1080.), settings=self.settings,
            record=lambda event, **data: self.events.append((event, data)))

    def test_three_stationary_frames_are_required_before_every_correction(self):
        with self.assertRaisesRegex(RuntimeError, '最大轮数'):
            self.run_loop([review()] * 6)
        self.assertEqual(self.moves_at, [3, 6])

    def test_bad_frame_resets_confirmation(self):
        with self.assertRaisesRegex(RuntimeError, '最大轮数'):
            self.run_loop([review(), review(), CircleMeasurementError('review'),
                           review(), review(), review()])
        self.assertEqual(self.moves_at, [6])

    def test_unstable_centers_never_supply_motion(self):
        with self.assertRaisesRegex(RuntimeError, '最大轮数'):
            self.run_loop([review(center=(1929.5 + i % 2, 1080.)) for i in range(6)])
        self.assertEqual(self.moves_at, [])

    def test_subthreshold_fallback_also_requires_confirmation_and_is_marked(self):
        self.run_loop([review(center=(1920.2, 1080.))] * 3)
        self.assertEqual(self.moves_at, [])
        self.assertEqual(self.calls, 3)
        self.assertEqual(self.events[-1][0], 'fine_aligned')
        self.assertTrue(self.events[-1][1]['smoothing_fallback_used'])

    def test_switch_to_strict_does_not_count_unconfirmed_fallback_frames(self):
        self.run_loop([review(center=(1920.2, 1080.))] * 2 + [hole()] * 3)
        self.assertEqual(self.calls, 5)
        self.assertFalse(self.events[-1][1]['smoothing_fallback_used'])


class CliTests(unittest.TestCase):
    def test_flag_is_opt_in_and_recorded_before_hardware_callback(self):
        import contextlib
        import io
        import test_robot_esd_visual_assembly as baseline
        ibvs = baseline.task_module.ibvs
        with patch.object(ibvs, 'FINE_SETTINGS'), patch.object(ibvs, 'FINE_ENABLED'), \
                patch.object(ibvs, 'CIRCLE_REFINE_URL'), patch.object(ibvs, 'CIRCLE_PLOTS_ENABLED'):
            ibvs.FINE_SETTINGS = CircleServoSettings()
            ibvs.configure_alignment(['--allow-smoothing-sensitive', '--smoothing-max-shift-px', '1.9'])
            self.assertTrue(ibvs.configure_servo()['fine_settings']['allow_smoothing_sensitive'])
            self.assertEqual(ibvs.FINE_SETTINGS.smoothing_max_shift_px, 1.9)
            ibvs.configure_alignment([])
            self.assertFalse(ibvs.FINE_SETTINGS.allow_smoothing_sensitive)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                ibvs.configure_alignment(['--allow-smoothing-sensitive', '--smoothing-max-shift-px', '3'])


if __name__ == '__main__':
    unittest.main()
