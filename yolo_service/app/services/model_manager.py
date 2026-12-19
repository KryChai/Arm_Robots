"""八类别模型的加载与串行推理；每个进程只持有一个模型实例。"""

from __future__ import annotations

import asyncio
from threading import Lock

import numpy as np
from ultralytics import YOLO

from app.core.config import MODEL_REGISTRY, MODEL_SPECS, UNIFIED_CLASS_NAMES
from app.core.exceptions import ServiceError
from app.core.logging import logger
from app.services.detection import class_ids_by_name


class ModelManager:
    """启动加载统一模型，所有业务共享同一把加载／推理锁。"""

    def __init__(self) -> None:
        self._models: dict[str, YOLO] = {}
        self._class_ids: dict[str, int] = {}
        self._lock = Lock()

    def load(self, key: str) -> None:
        spec = MODEL_REGISTRY[key]
        with self._lock:
            if key in self._models:
                return
            path = spec.path
            if not path.is_file():
                raise FileNotFoundError(
                    f"统一模型文件不存在：{path}；请放置 models/detectAll.pt 或配置 UNIFIED_MODEL_PATH"
                )
            model = YOLO(str(path))
            if model.task != "detect":
                raise ValueError("统一模型必须是目标检测模型（task=detect）")
            by_name = class_ids_by_name(model.names)
            required = set(UNIFIED_CLASS_NAMES)
            if len(by_name) != len(model.names) or set(by_name) != required:
                missing = sorted(required - by_name.keys())
                extra = sorted(by_name.keys() - required)
                raise ValueError(
                    f"统一模型必须包含八个不重复的业务类别；缺失={missing}，额外={extra}"
                )
            self._class_ids = by_name
            self._models[key] = model
            logger.info("统一模型加载成功：%s -> %s | 类别=%s", key, path, by_name)

    def load_all(self) -> None:
        for spec in MODEL_SPECS:
            self.load(spec.key)

    def class_id(self, name: str) -> int:
        """无检测结果时也能从已加载权重获得真实类别编号。"""
        return self._class_ids[name]

    def predict(self, key: str, image: np.ndarray, conf: float):
        spec = MODEL_REGISTRY[key]
        with self._lock:
            model = self._models.get(key)
            if model is None:
                raise ServiceError("统一模型尚未加载，请检查模型配置并重启服务", 503)
            return model.predict(source=image, conf=conf, imgsz=spec.image_size, verbose=False)

    def predict_single(self, key: str, image: np.ndarray, conf: float):
        results = self.predict(key, image, conf)
        return results[0] if results else None

    async def predict_single_async(self, key: str, image: np.ndarray, conf: float):
        return await asyncio.to_thread(self.predict_single, key, image, conf)
