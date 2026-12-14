"""Exercise the Linux guard with simulated memory readings."""

from evaluation import guarded


def test_guard_stops_before_consuming_the_guest_reserve(monkeypatch):
    """Stop the evaluator while its RSS stays below the process cap."""
    class EvaluationProcess:
        pid = 123

        def poll(self):
            return None

        def wait(self):
            return -15

    readings = iter([
        {"MemAvailable": 9 * guarded.GIB_KIB, "SwapFree": 4 * guarded.GIB_KIB},
        {"MemAvailable": guarded.RAM_RESERVE_KIB - 1, "SwapFree": 4 * guarded.GIB_KIB},
    ])
    process = EvaluationProcess()
    stopped = []
    monkeypatch.setattr(guarded, "memory_status", lambda: next(readings))
    monkeypatch.setattr(guarded.os, "sched_getaffinity", lambda pid: {0, 1})
    monkeypatch.setattr(guarded.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(guarded, "resident_memory", lambda pid: 3 * guarded.GIB_KIB)
    monkeypatch.setattr(guarded, "stop_group", stopped.append)
    report = {}
    assert guarded.guarded_evaluation(["--split", "val"], 1, report) == 125
    assert stopped == [process]
    assert report["minimum_available_kib"] == guarded.RAM_RESERVE_KIB - 1
