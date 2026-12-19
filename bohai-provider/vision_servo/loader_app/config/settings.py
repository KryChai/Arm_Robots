"""应用配置。

配置以 dataclass 描述，可序列化为 JSON 落盘到 ~/.vgac/settings.json。
节点级参数不放在这里，节点参数随工作流文件一起保存。
"""
from __future__ import annotations
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, get_type_hints
from loader_app.core.exceptions import ConfigError
from loader_app.core.logger import get_logger
from loader_app.core.types import RunMode
logger = get_logger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKSPACE = PROJECT_ROOT / 'workspace'

@dataclass
class ServiceSettings:
    """检测服务连接参数。"""
    base_url: str = 'http://localhost:8001'
    timeout_s: float = 15.0
    retries: int = 1
    default_conf: float = 0.5

@dataclass
class USBCameraSettings:
    """通过 OpenCV 采集的 USB/UVC 相机参数。"""

    device_index: int = 0
    backend: str = 'auto'
    fourcc: str = 'MJPG'
    discard_frames: int = 12
    best_of_frames: int = 5
    focus: int = -1
    save_dir: str = str(DEFAULT_WORKSPACE / 'captures' / 'usb')

    def validate(self, image_size: tuple[int, int] | None = None, *, require_4k=False) -> None:
        if require_4k and image_size != (3840, 2160):
            raise ConfigError("USB 真机必须使用 3840×2160 原图；旧分辨率的内参、UV 参考和雅可比需要重新标定")
        if type(self.device_index) is not int or self.device_index < 0:
            raise ConfigError('USB 相机序号必须为非负整数')
        if self.backend not in ('auto', 'dshow', 'msmf', 'v4l2'):
            raise ConfigError('USB 相机后端必须是 auto、dshow、msmf 或 v4l2')
        if self.fourcc != '' and (
            not isinstance(self.fourcc, str) or len(self.fourcc) != 4
            or not self.fourcc.isascii() or not self.fourcc.isprintable()
        ):
            raise ConfigError('USB 相机视频格式必须是四字符 FOURCC 或空字符串')
        if type(self.discard_frames) is not int or self.discard_frames < 0:
            raise ConfigError('USB 相机丢帧数必须为非负整数')
        if type(self.best_of_frames) is not int or self.best_of_frames < 1:
            raise ConfigError('USB 相机择优帧数必须为正整数')
        if type(self.focus) is not int or not (-1 <= self.focus <= 1023):
            raise ConfigError('USB 相机对焦值必须为 -1（不设置）或 0~1023 的整数')
        if image_size is not None and (
            len(image_size) != 2 or any(type(size) is not int or size < 1 for size in image_size)
        ):
            raise ConfigError('USB 相机图像分辨率必须为两个正整数')

@dataclass
class VirtualCameraSettings:
    """本地相机参数。

    image_dir 是离线模式下的默认图片目录，节点可以覆盖为具体文件。
    """
    image_dir: str = str(DEFAULT_WORKSPACE / 'images')
    loop_playback: bool = True

@dataclass
class RobotSettings:
    """机械臂连接参数，默认值取自 SDK 示例。"""
    ip: str = ''
    port: int = 2323
    password: str = ''
    handle: int = 1
    use_active_tcp: bool = True
    default_speed: float = 50.0
    default_acc: float = 100.0
    sdk_dir: str = str(PROJECT_ROOT / 'cgxiSDK')

@dataclass
class VirtualRobotSettings:
    """模拟机械臂（软件模拟器）参数。"""
    initial_pose: List[float] = field(default_factory=lambda: [0.0, -438.0, 887.0, -57.34, 0.0, -149.0])
    motion_delay_s: float = 0.05

@dataclass
class AppSettings:
    """应用总配置。"""
    mode: RunMode = RunMode.VIRTUAL
    workspace_dir: str = str(DEFAULT_WORKSPACE)
    service: ServiceSettings = field(default_factory=ServiceSettings)
    usb_camera: USBCameraSettings = field(default_factory=USBCameraSettings)
    virtual_camera: VirtualCameraSettings = field(default_factory=VirtualCameraSettings)
    robot: RobotSettings = field(default_factory=RobotSettings)
    virtual_robot: VirtualRobotSettings = field(default_factory=VirtualRobotSettings)

    @property
    def workspace(self) -> Path:
        return Path(self.workspace_dir)

    @property
    def log_dir(self) -> Path:
        return self.workspace / 'logs'

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data['mode'] = self.mode.value
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AppSettings':
        return _build_dataclass(cls, data)

    def ensure_directories(self):
        for p in (self.workspace, self.log_dir, Path(self.usb_camera.save_dir)):
            p.mkdir(parents=True, exist_ok=True)

    @classmethod
    def load(cls, path, *, mode: RunMode | str | None = None):
        try:
            data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
            if not isinstance(data, dict):
                raise TypeError('设备设置必须是 JSON 对象')
            file_mode = data.pop('mode', 'virtual')
            mode = RunMode(file_mode if mode is None else mode)
            if 'industrial_camera' in data:
                if mode is RunMode.REAL and 'usb_camera' not in data:
                    raise ConfigError('旧设备配置需要改为 usb_camera，请按现场文档确认 USB 相机序号')
                data.pop('industrial_camera')
            from loader_app.profile import decode
            result = decode(cls, data)
            result.mode = mode
            root = Path(path).resolve().parent.parent
            for obj, attr in ((result, 'workspace_dir'), (result.robot, 'sdk_dir'),
                              (result.usb_camera, 'save_dir'), (result.virtual_camera, 'image_dir')):
                p = Path(getattr(obj, attr))
                if not p.is_absolute():
                    setattr(obj, attr, str(root / p))
            return result
        except (OSError, ValueError, TypeError) as exc:
            raise ConfigError(f'设备配置读取失败: {exc}') from exc

def _build_dataclass(target_type: type, data: Any) -> Any:
    """按 dataclass 字段声明递归构造实例，忽略未知键。"""
    if not is_dataclass(target_type) or not isinstance(data, dict):
        return data
    type_hints = get_type_hints(target_type)
    kwargs: Dict[str, Any] = {}
    for f in fields(target_type):
        if f.name not in data:
            continue
        value = data[f.name]
        field_type = type_hints.get(f.name)
        if is_dataclass(field_type) if isinstance(field_type, type) else False:
            kwargs[f.name] = _build_dataclass(field_type, value)
        else:
            kwargs[f.name] = value
    instance = target_type(**kwargs)
    if isinstance(getattr(instance, 'mode', None), str):
        instance.mode = RunMode(instance.mode)
    return instance
