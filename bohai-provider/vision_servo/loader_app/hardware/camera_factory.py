from loader_app.core.types import CameraKind, RunMode
from loader_app.core.exceptions import ConfigError
from loader_app.hardware.usb_camera import USBCamera
from loader_app.hardware.virtual_camera import VirtualCamera


def create_camera(settings, kind, virtual_source=None, *, image_size=None):
    if kind is not CameraKind.USB:
        raise ConfigError('独立取放使用 USB 相机')
    if settings.mode is RunMode.VIRTUAL:
        return VirtualCamera(
            source=virtual_source or settings.virtual_camera.image_dir,
            kind=kind,
            loop=settings.virtual_camera.loop_playback,
        )
    return USBCamera(settings.usb_camera, image_size=image_size)
