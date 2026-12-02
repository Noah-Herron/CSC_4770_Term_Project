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


def case_path(root, workers, index, algorithm=None):
    directory = root / f"workers-{workers}"
    if algorithm is not None:
        directory /= algorithm
    return directory / f"trial-{index:03d}.json"


def read_case(root, workers, index, algorithm=None):
    path = case_path(root, workers, index, algorithm)
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    info = case_info(workers, index)
    order = algorithm_order(info["run"])
    valid_orders = (
        (order, tuple(name for name in order if name != "baseline"))
        if algorithm is None else ((algorithm,),)
    )
    try:
        timings = data["timings"]
        valid = (
            data["schema_version"] == 1
            and all(data[key] == value for key, value in info.items())
            and tuple(row["algorithm"] for row in timings) in valid_orders
            and all(row["verified"] is True and math.isfinite(row["server_seconds"])
                    and row["server_seconds"] > 0 for row in timings)
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid or unverified result file: {path}") from error
    if not valid:
        raise ValueError(f"Invalid or unverified result file: {path}")
    return data


def check_execution(path, case, execution):
    if case.get("execution", "process") != execution:
        raise ValueError(f"Result belongs to a different execution environment: {path}")


def completed_case(root, workers, index, execution, algorithm=None):
    combined = read_case(root, workers, index)
    if combined is not None:
        check_execution(case_path(root, workers, index), combined, execution)
        if algorithm is None or any(row["algorithm"] == algorithm for row in combined["timings"]):
            return combined
    if algorithm is not None:
        separate = read_case(root, workers, index, algorithm)
        if separate is not None:
            check_execution(case_path(root, workers, index, algorithm), separate, execution)
            return separate
    return None


def pending_indices(root, mode, workers, no_baseline=False, execution="process", algorithm=None):
    pending = []
    for index in indices_for(mode):
        case = completed_case(root, workers, index, execution, algorithm)
        if case is None or (algorithm is None and not no_baseline and len(case["timings"]) < len(ALGORITHMS)):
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


def run_case(root, workers, index, no_baseline=False, docker_multiply=None, selected_algorithm=None):
    path = case_path(root, workers, index, selected_algorithm)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        execution = "docker" if docker_multiply is not None else "process"
        existing = completed_case(root, workers, index, execution, selected_algorithm)
        if existing is not None and (selected_algorithm is not None or no_baseline or
                                     len(existing["timings"]) == len(ALGORITHMS)):
            print(f"Already complete: {path}")
            return

        # Set before importing NumPy and the algorithms. Spawned workers inherit these values.
        for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                     "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[name] = "1"
        os.environ.update(SUMMA2D_BLOCK="256", SUMMA2D_LOOKAHEAD="2")
        cpus = sorted(os.sched_getaffinity(0))
        if docker_multiply is None:
            if len(cpus) < workers + 1:
                raise RuntimeError(f"Need {workers + 1} allocated CPUs, found {len(cpus)}")
            os.sched_setaffinity(0, {cpus[0]})
            from runtime import multiply
        else:
            multiply = docker_multiply
        import numpy as np

        info = case_info(workers, index)
        hostname = os.environ.get("BENCHMARK_HOSTNAME", socket.gethostname())
        print(f"Starting {info} on {hostname} ({execution})", flush=True)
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
        order = algorithm_order(info["run"])
        requested = (selected_algorithm,) if selected_algorithm is not None else order
        for algorithm in requested:
            if algorithm in completed or (no_baseline and algorithm == "baseline"):
                continue
            print(f"Running {algorithm}", flush=True)
            result, seconds, details = multiply(algorithm, A, B, cpus[1:workers + 1])
            verify_result(result, expected)
            del result
            timings.append({
                "algorithm": algorithm, "server_seconds": seconds, "verified": True,
                "hostname": hostname, "numpy_version": np.__version__,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""), **details,
            })
            print(f"{algorithm}: {seconds:.6f} s, verified", flush=True)

        timings.sort(key=lambda row: order.index(row["algorithm"]))
        cpu_ids = cpus[:workers + 1]
        if execution == "docker":
            cpu_ids = [int(cpu) for cpu in os.environ["BENCHMARK_CPU_IDS"].split(",")]
        data = {
            **info, "schema_version": 1, "execution": execution, "hostname": hostname, "numpy_version": np.__version__,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""), "cpu_ids": cpu_ids, "timings": timings,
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


def saved_timings(root, workers, index):
    combined = read_case(root, workers, index)
    if combined is not None:
        for position, timing in enumerate(combined["timings"], start=1):
            yield case_path(root, workers, index), combined, position, timing

    recorded = {timing["algorithm"] for timing in combined["timings"]} if combined is not None else set()
    for algorithm in ALGORITHMS:
        if algorithm not in recorded:
            separate = read_case(root, workers, index, algorithm)
            if separate is not None:
                yield case_path(root, workers, index, algorithm), separate, 1, separate["timings"][0]


def summarize(root, mode, allow_incomplete):
    root.mkdir(parents=True, exist_ok=True)
    raw = []
    groups = {}
    missing = []
    execution = None
    for workers in WORKER_COUNTS:
        for index in indices_for(mode):
            timings = list(saved_timings(root, workers, index))
            info = case_info(workers, index)
            if not timings:
                missing.append(info)
                continue
            by_algorithm = {row["algorithm"]: row["server_seconds"] for _, _, _, row in timings}
            baseline_seconds = by_algorithm.get("baseline")
            for algorithm in ALGORITHMS:
                if algorithm not in by_algorithm:
                    missing.append({**info, "algorithm": algorithm})
            for path, case, position, timing in timings:
                if execution is None:
                    execution = case.get("execution", "process")
                check_execution(path, case, execution)
                algorithm = timing["algorithm"]
                seconds = timing["server_seconds"]
                speedup = baseline_seconds / seconds if baseline_seconds is not None else None
                raw.append({
                    **info, "algorithm": algorithm, "order": position,
                    "server_seconds": seconds, "speedup_vs_baseline": speedup if speedup is not None else "", "verified": timing["verified"],
                    "hostname": timing.get("hostname", case["hostname"]),
                    "numpy_version": timing.get("numpy_version", case["numpy_version"]),
                    "slurm_job_id": timing.get("slurm_job_id", case["slurm_job_id"]),
                    "execution": execution,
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
            "execution": execution,
        })

    write_csv(root / "runs.csv", ("workers", "size", "run", "seed", "algorithm", "order", "server_seconds",
              "speedup_vs_baseline", "verified", "hostname", "numpy_version", "slurm_job_id", "execution"), raw)
    write_csv(root / "summary.csv", ("size", "workers", "algorithm", "completed_runs", "median_server_seconds",
              "q1_server_seconds", "q3_server_seconds", "median_paired_speedup_vs_baseline", "paired_baseline_runs",
              "execution"), stats)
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
