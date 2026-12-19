"""Low-view handoff, tuning and offline estimation; no hardware access."""
import unittest
from unittest.mock import patch

import numpy as np
import test_robot_esd_visual_assembly as baseline
from servo_control import ServoSettings, ServoStepController
from tools.estimate_low_view_j import extract_pairs, fit_j, PRIOR_J

ibvs = baseline.task_module.ibvs


class TuningTests(unittest.TestCase):
    def test_entry_settings_and_fine_acceptance(self):
        settings = ibvs.create_servo_controller().settings
        self.assertEqual(settings.align_tol_px, 10.0)
        self.assertEqual((settings.gain, settings.max_gain), (.30, .50))
        self.assertEqual(settings.min_gain_scale, .5)
        self.assertIs(ibvs.J, ibvs.FINE_J)
        self.assertEqual(ibvs.FINE_SETTINGS.tolerance_px, 4.0)
        self.assertEqual(ibvs.FINE_SETTINGS.stability_px, 2.0)
        self.assertEqual(ibvs.FINE_SETTINGS.z_tolerance_mm, 1.0)
        self.assertEqual(ibvs.FINE_SETTINGS.arrival_tolerance_mm, .1)
        self.assertEqual(ibvs.FINE_SETTINGS.max_step_mm, .50)
        self.assertEqual((ibvs.FINE_SETTINGS.gain, ibvs.FINE_SETTINGS.max_gain), (.45, .70))
        config = ibvs.configure_servo()
        self.assertEqual(config['step_control']['increase_tolerance'], .1)
        self.assertEqual(config['fine_jacobian_px_per_mm'], ibvs.FINE_J.tolist())

    def test_backoff_stays_effective_and_bounded(self):
        controller = ibvs.create_servo_controller()
        for error in ([20., 0.], [25., 0.], [32., 0.], [45., 0.], [-500., 0.]):
            step = controller.step(error)
            self.assertGreaterEqual(step.gain_scale, .5)
            self.assertGreaterEqual(step.effective_gain, .15)
            self.assertLessEqual(np.linalg.norm(step.selected), 1.0)

    def test_matching_linear_model_reaches_ten_px_sooner(self):
        # Isolate controller tuning: identical plant and J, same stopping rule.
        def controls(controller):
            error = np.array([18.3, -19.1])
            for count in range(101):
                if np.linalg.norm(error) < 10:
                    return count
                error += ibvs.J @ controller.step(error).selected
            self.fail('did not reach the handoff threshold')
        old = ServoStepController(ibvs.J, ServoSettings(
            gain=.20, max_gain=.35, align_tol_px=10., min_gain_scale=.5,
            increase_tolerance=.1, recovery_factor=1.2))
        new = ibvs.create_servo_controller()
        self.assertLess(controls(new), controls(old))


class HandoffTests(baseline._RobotFixture):
    def test_fine_accepts_two_px_spread_and_rejects_larger_spread(self):
        from dataclasses import replace
        from test_circle_center_servo import hole

        self._patch(ibvs, 'FINE_ENABLED', True)
        self._patch(ibvs, 'FINE_SETTINGS', replace(ibvs.FINE_SETTINGS, max_iterations=3))
        for spread, accepted in ((2.0, True), (2.01, False)):
            with self.subTest(spread=spread), patch.object(ibvs.CircleRefinementClient, 'measure',
                    side_effect=[hole(center=(1920. + offset, 1080.))
                                 for offset in (-spread, 0., spread)]) as measure:
                self.motion_targets.clear()
                self.assertEqual(self.task.move_to_assembly_position([0., 0., 0.]), accepted)
                self.assertEqual(measure.call_count, 3)
                self.assertEqual(len(self.motion_targets), 1 if accepted else 0)

    def test_exactly_ten_still_corrects_then_below_ten_hands_off(self):
        self._patch(ibvs, 'ALIGN_TOL_PX', 10.)
        self.detect.side_effect = [(1930., 1080., .95), (1929., 1080., .95), None, None]
        self.assertTrue(self.task.move_to_assembly_position([1., 2., 0.]))
        self.assertEqual(len(self.motion_targets), 2)  # one correction and one offset

    def test_ten_px_handoff_runs_four_px_fine_threshold_and_requires_strict_boundary(self):
        from test_circle_center_servo import hole
        self._patch(ibvs, 'ALIGN_TOL_PX', 10.)
        self._patch(ibvs, 'FINE_ENABLED', True)
        self.detect.side_effect = [(1929., 1080., .95), None, None]
        with patch.object(ibvs.CircleRefinementClient, 'measure', side_effect=[
                hole(center=(1924., 1080.)), *[hole(center=(1923.75, 1080.)) for _ in range(3)]]) as measure:
            self.assertTrue(self.task.move_to_assembly_position([1., 2., 0.]))
        self.assertEqual(measure.call_count, 4)
        self.assertEqual(len(self.motion_targets), 2)  # fine correction then offset


class EstimatorTests(unittest.TestCase):
    def test_two_axis_response_is_recovered_despite_one_outlier(self):
        travel = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]] * 10)
        true_j = np.array([[-19., .7], [.2, 22.]])
        pixel = travel @ true_j.T
        pixel[-1] += [30., -30.]
        estimate = fit_j(travel, pixel)
        self.assertLess(np.linalg.norm(estimate - true_j), .2)
        self.assertLess(np.linalg.norm(estimate - true_j), np.linalg.norm(PRIOR_J - true_j))

    def test_single_direction_is_rejected(self):
        with self.assertRaises(ValueError):
            fit_j(np.ones((5, 2)), np.ones((5, 2)))

    def test_pose_before_control_and_same_hole_are_required(self):
        def row(event, **values):
            return dict(event=event, phase='servo_align', hole_index='1',
                        tcp_x_mm='', tcp_y_mm='', tcp_z_mm='',
                        error_u_px='0', error_v_px='0', **values)
        vision = row('vision')
        feedback = row('feedback')
        feedback.update(tcp_x_mm='0', tcp_y_mm='0', tcp_z_mm='141.24')
        later = dict(feedback, tcp_x_mm='.1')
        rows = [vision, feedback, row('control'), dict(vision, error_u_px='-2'), later]
        a, b = extract_pairs(rows)
        np.testing.assert_allclose(a, [[.1, 0.]])
        np.testing.assert_allclose(b, [[-2., 0.]])
        rows[3] = dict(rows[3], hole_index='2')
        self.assertEqual(len(extract_pairs(rows)[0]), 0)
        rows = [vision, row('control'), feedback, vision, later]
        self.assertEqual(len(extract_pairs(rows)[0]), 0)


if __name__ == '__main__':
    unittest.main()
