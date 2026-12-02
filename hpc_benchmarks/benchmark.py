#!/usr/bin/env python3
"""Plan, run, and compare the Slurm matrix multiplication experiments."""

import argparse
import csv
import fcntl
import json
import math
import os
import socket
import statistics
from pathlib import Path

SIZES = (100, 1000, 2500, 5000, 7500, 10000)
WORKER_COUNTS = (4, 8, 16)
ALGORITHMS = ("summa", "summa2d_auto", "kstream", "baseline")
REPEATS = 50
FIRST_SEED = 42
MODES = ("full", "smoke", "pilot")


def indices_for(mode):
    if mode == "smoke":
        return (0,)
    if mode == "pilot":
        return ((len(SIZES) - 1) * REPEATS,)
    return range(len(SIZES) * REPEATS)


def case_info(workers, index):
    size_index, repeat = divmod(index, REPEATS)
    return {"workers": workers, "size": SIZES[size_index], "run": repeat + 1, "seed": FIRST_SEED + repeat}


def algorithm_order(repeat):
    offset = (repeat - 1) % len(ALGORITHMS)
    return ALGORITHMS[offset:] + ALGORITHMS[:offset]


def case_path(root, workers, index):
    return root / f"workers-{workers}" / f"trial-{index:03d}.json"


def read_case(root, workers, index):
    path = case_path(root, workers, index)
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    info = case_info(workers, index)
    try:
        timings = data["timings"]
        valid = (
            data["schema_version"] == 1
            and all(data[key] == value for key, value in info.items())
            and tuple(row["algorithm"] for row in timings) in (
                algorithm_order(info["run"]),
                tuple(name for name in algorithm_order(info["run"]) if name != "baseline"),
            )
            and all(row["verified"] is True and math.isfinite(row["server_seconds"])
                    and row["server_seconds"] > 0 for row in timings)
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid or unverified result file: {path}") from error
    if not valid:
        raise ValueError(f"Invalid or unverified result file: {path}")
    return data


def pending_indices(root, mode, workers, no_baseline=False):
    pending = []
    for index in indices_for(mode):
        case = read_case(root, workers, index)
        if case is None or (not no_baseline and len(case["timings"]) < len(ALGORITHMS)):
            pending.append(index)
    return pending


def print_plan(root, mode, workers, no_baseline):
    if workers is not None:
        for index in pending_indices(root, mode, workers, no_baseline):
            print(index)
        return

    for count in WORKER_COUNTS:
        if pending_indices(root, mode, count, no_baseline):
            print(count)


def verify_result(result, expected):
    import numpy as np

    if result.shape != expected.shape:
        raise RuntimeError(f"Result shape {result.shape} differs from {expected.shape}")
    for start in range(0, expected.shape[0], 256):
        rows = slice(start, start + 256)
        if not np.array_equal(result[rows], expected[rows]):
            raise RuntimeError(f"NumPy verification failed for output rows {start}:{min(start + 256, len(expected))}")


def run_case(root, workers, index, no_baseline=False):
    path = case_path(root, workers, index)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = read_case(root, workers, index)
        if existing is not None and (no_baseline or len(existing["timings"]) == len(ALGORITHMS)):
            print(f"Already complete: {path}")
            return

        # Set before importing NumPy and the algorithms. Spawned workers inherit these values.
        for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                     "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[name] = "1"
        os.environ.update(SUMMA2D_BLOCK="256", SUMMA2D_LOOKAHEAD="2")
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) < workers + 1:
            raise RuntimeError(f"Need {workers + 1} allocated CPUs, found {len(cpus)}")
        os.sched_setaffinity(0, {cpus[0]})

        import numpy as np
        from runtime import multiply

        info = case_info(workers, index)
        print(f"Starting {info} on {socket.gethostname()}", flush=True)
        rng = np.random.default_rng(info["seed"])
        shape = (info["size"], info["size"])
        A = rng.integers(1, 10, shape).astype(np.float64)
        B = rng.integers(1, 10, shape).astype(np.float64)
        expected = A @ B
        timings = [] if existing is None else existing["timings"][:]
        if existing is not None:
            for row in timings:
                for key in ("hostname", "numpy_version", "slurm_job_id"):
                    row.setdefault(key, existing[key])
        completed = {row["algorithm"] for row in timings}
        for algorithm in algorithm_order(info["run"]):
            if algorithm in completed or (no_baseline and algorithm == "baseline"):
                continue
            print(f"Running {algorithm}", flush=True)
            result, seconds, details = multiply(algorithm, A, B, cpus[1:workers + 1])
            verify_result(result, expected)
            del result
            timings.append({
                "algorithm": algorithm, "server_seconds": seconds, "verified": True,
                "hostname": socket.gethostname(), "numpy_version": np.__version__,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""), **details,
            })
            print(f"{algorithm}: {seconds:.6f} s, verified", flush=True)

        timings.sort(key=lambda row: algorithm_order(info["run"]).index(row["algorithm"]))
        data = {
            **info, "schema_version": 1, "hostname": socket.gethostname(), "numpy_version": np.__version__,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""), "cpu_ids": cpus[:workers + 1], "timings": timings,
        }
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        temp.replace(path)
        print(f"Saved {path}", flush=True)


def write_csv(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, mode, allow_incomplete):
    root.mkdir(parents=True, exist_ok=True)
    raw = []
    groups = {}
    missing = []
    for workers in WORKER_COUNTS:
        for index in indices_for(mode):
            case = read_case(root, workers, index)
            if case is None:
                missing.append(case_info(workers, index))
                continue
            baseline_seconds = next((row["server_seconds"] for row in case["timings"] if row["algorithm"] == "baseline"), None)
            if baseline_seconds is None:
                missing.append({**case_info(workers, index), "algorithm": "baseline"})
            for position, timing in enumerate(case["timings"], start=1):
                algorithm = timing["algorithm"]
                seconds = timing["server_seconds"]
                speedup = baseline_seconds / seconds if baseline_seconds is not None else None
                raw.append({
                    **case_info(workers, index), "algorithm": algorithm, "order": position,
                    "server_seconds": seconds, "speedup_vs_baseline": speedup if speedup is not None else "", "verified": timing["verified"],
                    "hostname": timing.get("hostname", case["hostname"]),
                    "numpy_version": timing.get("numpy_version", case["numpy_version"]),
                    "slurm_job_id": timing.get("slurm_job_id", case["slurm_job_id"]),
                })
                groups.setdefault((case["size"], workers, algorithm), []).append((seconds, speedup))

    stats = []
    for (size, workers, algorithm), pairs in sorted(groups.items()):
        times, speedups = zip(*pairs)
        paired_speedups = [speedup for speedup in speedups if speedup is not None]
        q1, _, q3 = statistics.quantiles(times, n=4, method="inclusive") if len(times) > 1 else (times[0],) * 3
        stats.append({
            "size": size, "workers": workers, "algorithm": algorithm, "completed_runs": len(times),
            "median_server_seconds": statistics.median(times), "q1_server_seconds": q1, "q3_server_seconds": q3,
            "median_paired_speedup_vs_baseline": statistics.median(paired_speedups) if paired_speedups else "",
            "paired_baseline_runs": len(paired_speedups),
        })

    write_csv(root / "runs.csv", ("workers", "size", "run", "seed", "algorithm", "order", "server_seconds",
              "speedup_vs_baseline", "verified", "hostname", "numpy_version", "slurm_job_id"), raw)
    write_csv(root / "summary.csv", ("size", "workers", "algorithm", "completed_runs", "median_server_seconds",
              "q1_server_seconds", "q3_server_seconds", "median_paired_speedup_vs_baseline", "paired_baseline_runs"), stats)
    write_csv(root / "missing.csv", ("workers", "size", "run", "seed", "algorithm"), missing)
    expected = len(WORKER_COUNTS) * len(indices_for(mode)) * len(ALGORITHMS)
    print(f"{len(raw)}/{expected} verified timings. CSVs in {root}")
    return 1 if missing and not allow_incomplete else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "run", "summarize"):
        subparser = commands.add_parser(command)
        subparser.add_argument("result_dir", type=Path)
        if command == "run":
            subparser.add_argument("workers", type=int, choices=WORKER_COUNTS)
            subparser.add_argument("index", type=int, metavar="TRIAL_INDEX")
        else:
            subparser.add_argument("--mode", choices=MODES, default="full")
    commands.choices["plan"].add_argument("--workers", type=int, choices=WORKER_COUNTS,
                                          help="List pending trial IDs for one worker count")
    for command in ("plan", "run"):
        commands.choices[command].add_argument("--no-baseline", action="store_true")
    commands.choices["summarize"].add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    if args.command == "plan":
        print_plan(args.result_dir, args.mode, args.workers, args.no_baseline)
    elif args.command == "run":
        if args.index not in indices_for("full"):
            parser.error(f"TRIAL_INDEX must be between 0 and {len(indices_for('full')) - 1}")
        run_case(args.result_dir, args.workers, args.index, args.no_baseline)
    else:
        return summarize(args.result_dir, args.mode, args.allow_incomplete)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
