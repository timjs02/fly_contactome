"""Stage-timing tests modeled on the cProfile approach in ``src/testing.py``.

``src/testing.py`` times individual pipeline stages by running each stage once
under :class:`cProfile.Profile` and reading the stage function's cumulative
time back out of ``pstats``. These tests reuse that idea with a small
reusable helper and verify that stage durations are actually recorded,
aggregated across repeats, and consistent with wall-clock time.
"""

import cProfile
import io
import pstats
import statistics
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import pytest

CONTACTOME_DIR = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = CONTACTOME_DIR / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))


def profile_stage(stage, *args, **kwargs):
    """Run one stage under cProfile and return ``(result, duration_seconds, profiler)``.

    Mirrors ``_timer.profile_once`` in ``src/testing.py``: the stage wrapper is
    called exactly once, so its cumulative time in the profile statistics is
    the stage duration.
    """
    profiler = cProfile.Profile()
    result = profiler.runcall(stage, *args, **kwargs)

    code = stage.__code__
    key = (code.co_filename, code.co_firstlineno, code.co_name)
    stats = pstats.Stats(profiler)
    if key not in stats.stats:
        raise RuntimeError(f"Could not find profiled timing for {stage.__name__}")

    duration = stats.stats[key][3]
    return result, duration, profiler


class StageTimer:
    """Record elapsed time for named stages and summarize repeats per stage.

    Each stage is profiled with :func:`profile_stage`, so the recorded duration
    is the stage's cumulative cProfile time. ``summary()`` reports the median
    duration of each stage across its recorded repeats, like the medians
    printed by ``_timer`` in ``src/testing.py``.
    """

    def __init__(self) -> None:
        self._durations: dict[str, list[float]] = {}
        self._profilers: dict[str, list[cProfile.Profile]] = {}
        self._results: dict[str, list] = {}

    def run(self, name: str, stage, *args, **kwargs):
        result, duration, profiler = profile_stage(stage, *args, **kwargs)
        self._durations.setdefault(name, []).append(duration)
        self._profilers.setdefault(name, []).append(profiler)
        self._results.setdefault(name, []).append(result)
        return result

    def durations(self, name: str) -> list[float]:
        return list(self._durations[name])

    def median(self, name: str) -> float:
        return float(statistics.median(self._durations[name]))

    def results(self, name: str) -> list:
        return list(self._results[name])

    def summary(self) -> dict[str, float]:
        return {name: self.median(name) for name in self._durations}

    def print_top(self, name: str, sort_by: str = "cumulative", limit: int = 20) -> str:
        """Print a sorted profile report for one stage, like ``_timer`` does."""
        profiles = self._profilers[name]
        stream = io.StringIO()
        stats = pstats.Stats(profiles[0], stream=stream)
        for extra in profiles[1:]:
            stats.add(extra)
        stats.sort_stats(sort_by).print_stats(limit)
        return stream.getvalue()


def _sleepy_stage(seconds: float):
    def stage():
        time.sleep(seconds)
        return seconds

    return stage


def test_profile_stage_records_positive_duration():
    _, duration, _ = profile_stage(_sleepy_stage(0.05))
    assert duration >= 0.05
    assert duration < 5.0


def test_profile_stage_duration_tracks_workload():
    _, short_duration, _ = profile_stage(_sleepy_stage(0.01))
    _, long_duration, _ = profile_stage(_sleepy_stage(0.08))
    assert long_duration > short_duration


def test_profile_stage_returns_result_and_matches_wall_clock():
    def stage():
        time.sleep(0.02)
        return 42

    started = time.perf_counter()
    result, duration, _ = profile_stage(stage)
    elapsed = time.perf_counter() - started

    assert result == 42
    # cProfile adds overhead, so the recorded duration can only exceed the
    # wall clock by a small amount, never undercut it.
    assert duration >= 0.02
    assert duration <= elapsed + 0.1


def test_profile_stage_records_outer_cumulative_time_for_nested_stages():
    """A stage that calls inner work is timed by its full cumulative duration."""

    def inner():
        time.sleep(0.02)
        return "inner"

    def outer_stage():
        time.sleep(0.01)
        return inner()

    result, duration, _ = profile_stage(outer_stage)
    assert result == "inner"
    # The outer stage's cumulative time includes everything it called.
    assert duration >= 0.03


def test_stage_timer_records_named_stages():
    timer = StageTimer()
    timer.run("select", _sleepy_stage(0.01))
    timer.run("project", _sleepy_stage(0.02))

    assert timer.median("select") >= 0.01
    assert timer.median("project") >= 0.02
    assert set(timer.summary()) == {"select", "project"}
    assert timer.summary()["project"] > timer.summary()["select"]


def test_stage_timer_aggregates_repeats_with_median():
    timer = StageTimer()
    for _ in range(5):
        timer.run("stage", _sleepy_stage(0.01))

    durations = timer.durations("stage")
    assert len(durations) == 5
    assert all(duration >= 0.01 for duration in durations)
    assert timer.median("stage") == pytest.approx(statistics.median(durations))


def test_stage_timer_keeps_results_per_repeat():
    timer = StageTimer()
    for repeat in range(3):
        timer.run("stage", lambda repeat=repeat: repeat)

    assert timer.results("stage") == [0, 1, 2]


def test_stage_timer_prints_sorted_profile_report():
    timer = StageTimer()
    timer.run("stage", _sleepy_stage(0.01))

    report = timer.print_top("stage", sort_by="cumulative", limit=10)
    assert "stage" in report
    assert "cumulative" in report.lower() or "cumtime" in report.lower()


def test_stage_timer_summarizes_full_program_run():
    """Time every stage of a small synthetic program, like a real pipeline."""

    def load_stage():
        time.sleep(0.01)
        return list(range(1000))

    def process_stage(data):
        time.sleep(0.02)
        return [value * 2 for value in data]

    timer = StageTimer()
    data = timer.run("load", load_stage)
    timer.run("process", process_stage, data)

    summary = timer.summary()
    assert set(summary) == {"load", "process"}
    assert summary["process"] > summary["load"]
    assert timer.results("process")[0] == [value * 2 for value in range(1000)]
