"""Run the evaluator with the Linux memory and worker limits used for recovery."""

import argparse
from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

GIB_KIB = 1024 ** 2
RSS_LIMIT_KIB = 6 * GIB_KIB
RAM_RESERVE_KIB = 4 * GIB_KIB
SWAP_GROWTH_LIMIT_KIB = 128 * 1024
EVALUATOR = """import runpy
from joblib import parallel_config
with parallel_config(backend="sequential"):
    runpy.run_module("evaluation.evaluate", run_name="__main__")
"""


def memory_status():
    """Read available guest RAM and free swap in KiB."""
    return {key: int(value.split()[0]) for key, value in
            (line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
            if key in ("MemAvailable", "SwapFree")}


def resident_memory(pid):
    """Sum the current resident memory of the process group leader and its children."""
    proc = Path("/proc") / str(pid)
    try:
        status = (proc / "status").read_text().splitlines()
        children = (proc / f"task/{pid}/children").read_text().split()
    except (FileNotFoundError, ProcessLookupError):
        return 0
    resident = next((int(line.split()[1]) for line in status if line.startswith("VmRSS:")), 0)
    return resident + sum(resident_memory(int(child)) for child in children)


def stop_group(process):
    """Terminate the evaluator and any worker processes together."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def guarded_evaluation(args, threads, report):
    """Score inside the memory budget and retain the measurements even on failure."""
    baseline = memory_status()
    report.update(available_at_start_kib=baseline["MemAvailable"], minimum_available_kib=baseline["MemAvailable"],
                  peak_sampled_rss_kib=0, peak_swap_growth_kib=0, stop_reason=None)
    if baseline["MemAvailable"] < RAM_RESERVE_KIB + GIB_KIB:
        report["stop_reason"] = "Available RAM was below 5 GiB at startup."
        return 125
    cpus = ",".join(map(str, sorted(os.sched_getaffinity(0))[:threads]))
    env = dict(os.environ, PYTHONHASHSEED="42", PYTHONUNBUFFERED="1",
               LOKY_MAX_CPU_COUNT="1", TOKENIZERS_PARALLELISM="false")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
        env[key] = str(threads)
    process = subprocess.Popen(["taskset", "-c", cpus, sys.executable, "-c", EVALUATOR, *args],
                               env=env, start_new_session=True)
    try:
        while process.poll() is None:
            current = memory_status()
            resident = resident_memory(process.pid)
            swap_growth = baseline["SwapFree"] - current["SwapFree"]
            report["peak_sampled_rss_kib"] = max(report["peak_sampled_rss_kib"], resident)
            report["minimum_available_kib"] = min(report["minimum_available_kib"], current["MemAvailable"])
            report["peak_swap_growth_kib"] = max(report["peak_swap_growth_kib"], swap_growth)
            if (resident >= RSS_LIMIT_KIB or current["MemAvailable"] < RAM_RESERVE_KIB
                    or swap_growth > SWAP_GROWTH_LIMIT_KIB):
                report["stop_reason"] = "Memory guard reached the RSS, available RAM or swap limit."
                stop_group(process)
                process.wait()
                return 125
            time.sleep(0.1)
    except BaseException:
        stop_group(process)
        process.wait()
        raise
    return process.wait()


def main(argv=None):
    """Run one evaluator command and write a new local resource report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1, choices=(1, 2), help="CPU and numeric library thread limit.")
    parser.add_argument("--memory-log", type=Path, required=True, help="New JSON path for the peak memory measurements.")
    parser.add_argument("evaluator_args", nargs=argparse.REMAINDER, help="Evaluator options after --.")
    args = parser.parse_args(argv)
    evaluator_args = args.evaluator_args
    if evaluator_args and evaluator_args[0] == "--":
        evaluator_args = evaluator_args[1:]
    if not evaluator_args:
        parser.error("Supply the evaluation options after --.")
    args.memory_log.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "cpu_threads": args.threads, "rss_limit_kib": RSS_LIMIT_KIB, "ram_reserve_kib": RAM_RESERVE_KIB,
    }
    started = time.monotonic()
    with args.memory_log.open("x", encoding="utf-8") as log:
        try:
            report["exit_code"] = guarded_evaluation(evaluator_args, args.threads, report)
        finally:
            report["elapsed_seconds"] = round(time.monotonic() - started, 2)
            json.dump(report, log, indent=2)
            log.write("\n")
    if report["stop_reason"]:
        print(report["stop_reason"], file=sys.stderr)
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
