"""统一计时规范：单调时钟、毫秒、三位小数、同名累计，计数单独保存。"""

import math
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter_ns as clock_ns


class StageTimings(dict[str, float]):
    def __init__(self):
        super().__init__()
        self._totals_ns: dict[str, int] = {}
        self._counters: dict[str, int] = {}

    @staticmethod
    def name(stage: str) -> str:
        stage = {"predict": "yolo_predict", "detect_parse": "detection_parse"}.get(stage, stage)
        return stage if stage.endswith("_ms") else stage + "_ms"

    def add_ms(self, stage: str, elapsed: float) -> None:
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("耗时必须是非负有限毫秒数")
        name = self.name(stage)
        self._totals_ns[name] = self._totals_ns.get(name, 0) + round(elapsed * 1_000_000)
        self[name] = round(self._totals_ns[name] / 1_000_000, 3)

    def record(self, stage: str, started_ns: int) -> None:
        self.add_ms(stage, (clock_ns() - started_ns) / 1_000_000)

    @contextmanager
    def measure(self, stage: str):
        started_ns = clock_ns()
        try:
            yield
        finally:
            self.record(stage, started_ns)

    def count(self, name: str, amount: int = 1) -> None:
        self._counters[name] = self._counters.get(name, 0) + amount

    def as_dict(self, digits: int = 3) -> dict[str, float]:
        return {key: round(value, digits) for key, value in self.items()}

    def as_count_dict(self) -> dict[str, int]:
        return dict(self._counters)

    def format(self, prefix: str = "", digits: int = 3) -> str:
        return " ".join(f"{key}={value:.{digits}f}ms" for key, value in self.items()
                        if key.startswith(prefix)) or "-"

    def format_counts(self, prefix: str = "") -> str:
        return " ".join(f"{key}={value}" for key, value in self._counters.items()
                        if key.startswith(prefix)) or "-"


_TIMER: ContextVar[StageTimings | None] = ContextVar("stage_timer", default=None)


def start_timer() -> StageTimings:
    timer = StageTimings()
    _TIMER.set(timer)
    return timer


def current_timer() -> StageTimings | None:
    return _TIMER.get()


@contextmanager
def timing_context(timer: StageTimings | None = None):
    if timer is None:
        timer = StageTimings()
    token = _TIMER.set(timer)
    try:
        yield timer
    finally:
        _TIMER.reset(token)


@contextmanager
def stage(name: str):
    timer = current_timer()
    if timer is None:
        yield
    else:
        with timer.measure(name):
            yield


def count(name: str, amount: int = 1) -> None:
    timer = current_timer()
    if timer is not None:
        timer.count(name, amount)
