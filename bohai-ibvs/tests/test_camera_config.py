"""4K capture contract and failure cleanup, without camera or robot hardware."""
import os
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import camera_config as config


class CameraFormatTests(unittest.TestCase):
    def test_new_camera_center_and_full_resolution_jpeg(self):
        self.assertEqual(config.IMAGE_CENTER, (1920, 1080))
        frame = np.zeros((2160, 3840, 3), np.uint8)
        self.assertIs(config.validate_frame(frame), frame)
        ok, jpeg = cv2.imencode(".jpg", frame)
        self.assertTrue(ok)
        self.assertEqual(cv2.imdecode(jpeg, cv2.IMREAD_COLOR).shape, (2160, 3840, 3))

    def test_lower_resolution_cannot_be_silently_upscaled(self):
        for shape in ((1440, 2560, 3), (720, 1280, 3)):
            with self.subTest(shape=shape), self.assertRaises(RuntimeError):
                config.validate_frame(np.zeros(shape, np.uint8))

    def test_capture_uses_platform_backend_and_releases_on_configuration_error(self):
        capture = Mock()
        capture.isOpened.return_value = True
        with patch.object(config.cv2, "VideoCapture", return_value=capture) as factory, \
                patch.object(config, "configure_capture", side_effect=RuntimeError("driver failure")):
            with self.assertRaisesRegex(RuntimeError, "driver failure"):
                config.open_camera(2)
        factory.assert_called_once_with(2, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        capture.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
