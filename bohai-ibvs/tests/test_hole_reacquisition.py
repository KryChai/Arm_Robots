"""Image identity and bounded motion regressions; no cameras or robot SDK."""
import unittest
import cv2
import numpy as np
from hole_reacquisition import locate_same_hole
from photo_coarse_control import photo_step


class ImageRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(17).integers(0, 256, (600, 800, 3), dtype=np.uint8)
        cv2.circle(self.frame, (400, 300), 30, (20, 20, 20), -1)

    def test_same_hole_follows_scene_motion_instead_of_closer_distractor(self):
        moved = cv2.warpAffine(self.frame, np.float32([[1, 0, 80], [0, 1, -40]]), (800, 600))
        cv2.circle(moved, (400, 300), 30, (20, 20, 20), -1)
        result = locate_same_hole(self.frame, moved, (400, 300))
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result, [480, 260], atol=2)

    def test_unrelated_or_textureless_images_cannot_recover_identity(self):
        other = np.random.default_rng(18).integers(0, 256, self.frame.shape, dtype=np.uint8)
        self.assertIsNone(locate_same_hole(self.frame, other, (400, 300)))
        blank = np.zeros_like(self.frame)
        self.assertIsNone(locate_same_hole(blank, blank, (400, 300)))

    def test_recovery_does_not_bridge_large_scale_change_or_image_size_change(self):
        moved = cv2.warpAffine(self.frame, np.float32([[1.5, 0, -200], [0, 1.5, -150]]), (800, 600))
        self.assertIsNone(locate_same_hole(self.frame, moved, (400, 300)))
        self.assertIsNone(locate_same_hole(self.frame, moved[:500], (400, 300)))

    def test_large_error_never_exceeds_two_millimeter_step(self):
        matrix = np.array([[-6.40, .22], [.12, 6.26]])
        error = [267.302246, -592.653381]
        _, request = photo_step(error, matrix, minimum=.60, maximum=.85, tolerance=10)
        _, step = photo_step(error, matrix, minimum=.60, maximum=.85, tolerance=10, max_step_mm=2)
        self.assertGreater(np.linalg.norm(request), 50)
        self.assertAlmostEqual(np.linalg.norm(step), 2)
        self.assertGreater(np.dot(step, request), 0)
        self.assertLess(np.linalg.norm(np.asarray(error) + matrix @ step), np.linalg.norm(error))
        for limit in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                photo_step(error, matrix, max_step_mm=limit)
