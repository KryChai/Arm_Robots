"""应用配置与模型注册表。

所有可配置项集中在 :class:`Settings`，模型文件统一由 :class:`ModelSpec`
描述，避免路径散落在业务代码中。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# 项目根目录：app/core/config.py -> app -> 项目根目录
BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = BASE_DIR / "models"


def _env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    app_name: str = "yolov8_detecter"
    version: str = "3.0"
    host: str = os.getenv("HOST", "127.0.0.1")
    port: int = int(os.getenv("PORT", "8001"))
    default_conf: float = 0.5
    models_dir: Path = MODELS_DIR
    # 运行日志与业务 JSONL 的根目录
    log_dir: Path = Path(os.getenv("LOG_DIR", str(BASE_DIR / "logs")))
    # 业务数据 JSONL 留底总开关
    business_log_enabled: bool = _env_flag("BUSINESS_LOG_ENABLED", "1")
    # /health 探活请求是否写入请求日志
    log_health_check: bool = _env_flag("LOG_HEALTH_CHECK", "0")
    # 业务 JSONL 保留天数（超期自动清理）
    business_log_retention_days: int = int(os.getenv("BUSINESS_LOG_RETENTION_DAYS", "30"))


settings = Settings()


@dataclass(frozen=True)
class ModelSpec:
    """单个检测模型的元信息。"""

    key: str
    filename: str
    image_size: int | None = None

    @property
    def path(self) -> Path:
        return settings.models_dir / self.filename


# 所有业务共用八类别权重；此顺序描述当前权重，业务筛选按名称解析 ID。
UNIFIED_CLASS_NAMES = (
    "hole7", "bolt7", "hole11", "bolt11", "hole7_on_mid",
    "hole7_on_table", "hole11_on_table", "basehole",
)
UNIFIED_MODEL = ModelSpec("unified", os.getenv("UNIFIED_MODEL_PATH", "detectAll.pt"), 1280)
MODEL_SPECS = (UNIFIED_MODEL,)
MODEL_REGISTRY = {spec.key: spec for spec in MODEL_SPECS}
