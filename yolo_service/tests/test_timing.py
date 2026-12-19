"""统一计时的精度、异常、嵌套与异步线程上下文隔离。"""
import asyncio

import pytest

from app.core import timing


def test_repeated_alias_stages_accumulate_before_rounding(monkeypatch):
    ticks = iter([0, 400, 1000, 1400, 2000, 2400])
    monkeypatch.setattr(timing, "clock_ns", lambda: next(ticks))
    timer = timing.StageTimings()
    for name in ("predict", "yolo_predict_ms", "predict"):
        with timer.measure(name):
            pass
    assert timer.as_dict() == {"yolo_predict_ms": .001}
    timer.count("iterations", 2)
    timer.count("iterations", 3)
    assert timer.as_count_dict() == {"iterations": 5}
    assert "iterations" not in timer


def test_exception_records_nested_stages_and_restores_context(monkeypatch):
    ticks = iter([0, 1_000_000, 3_000_000, 5_000_000])
    monkeypatch.setattr(timing, "clock_ns", lambda: next(ticks))
    previous = timing.current_timer()
    with timing.timing_context() as timer:
        with pytest.raises(RuntimeError):
            with timer.measure("outer"):
                with timer.measure("inner_ms"):
                    raise RuntimeError("expected")
        assert timing.current_timer() is timer
    assert timing.current_timer() is previous
    assert timer == {"inner_ms": 2., "outer_ms": 5.}
    snapshot = timer.as_dict()
    timer.add_ms("inner", 1)
    assert snapshot["inner_ms"] == 2
    assert timer["inner_ms"] == 3


def test_parallel_requests_and_thread_tasks_have_isolated_timers():
    async def request(name):
        with timing.timing_context() as timer:
            def work():
                assert timing.current_timer() is timer
                with timing.stage(name):
                    timing.count("jobs")
            await asyncio.to_thread(work)
            await asyncio.sleep(0)
            return timer
    async def run():
        return await asyncio.gather(request("one"), request("two"))
    one, two = asyncio.run(run())
    assert set(one) == {"one_ms"} and set(two) == {"two_ms"}
    assert one.as_count_dict() == two.as_count_dict() == {"jobs": 1}


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_reject_invalid_external_measurements(value):
    with pytest.raises(ValueError):
        timing.StageTimings().add_ms("inference", value)


def test_old_import_path_shares_implementation():
    from app.core.logging import StageTimer
    assert StageTimer is timing.StageTimings
