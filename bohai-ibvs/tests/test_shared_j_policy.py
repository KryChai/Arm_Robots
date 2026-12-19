"""Shared Jacobian and no historical-best early termination; no hardware."""
import unittest
import numpy as np
import test_robot_esd_visual_assembly as baseline
from photo_coarse_control import photo_step
from unittest.mock import Mock
module=baseline.task_module
ibvs=module.ibvs


class SharedJacobianConfigTests(unittest.TestCase):
    def test_photo_uses_its_own_matrix_and_near_stages_share_fine_matrix(self):
        self.assertIs(ibvs.J,ibvs.FINE_J)
        self.assertIsNot(module.COARSE_J,ibvs.FINE_J)
        photo_matrix = module.COARSE_J
        settings = module.task_control_config("adaptive")
        config = settings["photo_coarse"]
        np.testing.assert_array_equal(config["jacobian"], photo_matrix)
        self.assertEqual((config["gain_min"], config["gain_max"]), (0.60, 0.85))
        self.assertIsNone(config["max_step_mm"])
        low_view = settings["step_control"]
        self.assertEqual((low_view["gain"], low_view["max_gain"], low_view["max_step_mm"]),
                         (0.50, 0.80, 2.0))
        np.testing.assert_allclose(ibvs.create_servo_controller().inverse,np.linalg.inv(ibvs.FINE_J))
        error=np.array([30.,-15.])
        gain, delta = photo_step(error, module.COARSE_J,
                                 minimum=config["gain_min"], maximum=config["gain_max"])
        np.testing.assert_allclose(delta, -gain * np.linalg.solve(photo_matrix, error))


class NoHistoricalBestExitTests(baseline._RobotFixture):
    def test_low_view_plateau_can_recover_after_seven_steps(self):
        self.detect.side_effect=[(1923.,1080.,.95)]*7+[(1920.,1080.,.95),None,None]
        self.assertTrue(self.task.move_to_assembly_position([1,2,0]))
        self.assertEqual(len(self.motion_targets),8)  # seven controls plus offset

    def test_photo_view_plateau_can_recover_after_seven_steps(self):
        self.joints=list(module.PHOTO_JOINT_ANGLES)
        detector=self._patch(ibvs,"detect_nearest_hole",side_effect=[(1930.,1080.,.95)]*7+[(1929.,1080.,.95)])
        self.assertTrue(self.task.coarse_align_at_photo())
        self.assertEqual(detector.call_count,8)
        self.assertEqual(len(self.motion_targets),7)

    def test_standalone_plateau_can_recover_after_ten_steps(self):
        self.detect.side_effect=[(1923.,1080.,.95)]*10+[(1920.,1080.,.95)]
        robot=Mock()
        robot.get_current_tcp_pose.side_effect=lambda:self.tcp.copy()
        self.assertEqual(ibvs.servo_align(robot,self.tcp_offset),self.tcp)
        self.assertEqual(robot.move_to_joint.call_count,10)
