"""Shared 4K USB capture format; display size never changes source pixels."""
import os

import cv2

CAM_WIDTH = 3840
CAM_HEIGHT = 2160
CAM_FPS = 30
CAM_FOURCC = "MJPG"
IMAGE_CENTER = (CAM_WIDTH / 2, CAM_HEIGHT / 2)
PREVIEW_WIDTH = 1280
PREVIEW_HEIGHT = 720
# Existing robot Jacobians were measured with the previous camera. Resolution
# changes do not establish the focal length, field of view or px/mm of this lens.
CALIBRATION_STATUS = "unverified_new_4k_camera"


def configure_capture(capture, width=CAM_WIDTH, height=CAM_HEIGHT, fps=CAM_FPS):
    """Use the tested MJPEG mode, including FPS negotiation, before first read."""
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*CAM_FOURCC))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, fps)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def open_camera(index=0, width=CAM_WIDTH, height=CAM_HEIGHT, fps=CAM_FPS):
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    capture = cv2.VideoCapture(index, backend)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"无法打开 USB 相机 {index}")
    try:
        configure_capture(capture, width, height, fps)
    except BaseException:
        capture.release()
        raise
    return capture


def validate_frame(frame, width=CAM_WIDTH, height=CAM_HEIGHT):
    """Reject silent camera fallback instead of upscaling a smaller image."""
    actual = None if frame is None else frame.shape[1::-1]
    if actual != (width, height):
        raise RuntimeError(f"相机实际分辨率 {actual} 与视觉配置 {width}×{height} 不一致")
    return frame
