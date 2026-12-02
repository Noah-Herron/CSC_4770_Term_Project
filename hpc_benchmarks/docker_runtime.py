"""Launch one Docker benchmark job, or serve one of its container roles."""

import argparse
import os
import signal
import socket
import subprocess
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

from benchmark import ALGORITHMS, MODES, WORKER_COUNTS, pending_indices, run_case

COORDINATOR = ("coordinator", 6000)
WORKER_PORT = 6001
PEER_PORT = 7000


def connect(address):
    from protocol import SOCKET_TIMEOUT
    from runtime import tune

    deadline = time.monotonic() + SOCKET_TIMEOUT
    while True:
        try:
            connection = socket.create_connection(address, timeout=2)
        except OSError as error:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Could not reach {address[0]}:{address[1]}") from error
            time.sleep(0.2)
        else:
            tune(connection)
            return connection


def serve_container_worker():
    from broadcast import PeerListener
    from runtime import serve_worker, tune

    listener = PeerListener(port=PEER_PORT)
    try:
        with socket.create_server(("0.0.0.0", WORKER_PORT)) as server:
            while True:
                connection, _ = server.accept()
                with connection:
                    tune(connection)
                    serve_worker(connection, listener)
    finally:
        listener.close()


def serve_coordinator(workers):
    from protocol import recv_array, recv_msg, send_array, send_msg
    from runtime import distribute, tune

    peers = [(f"worker-{rank}", PEER_PORT) for rank in range(workers)]
    with socket.create_server(("0.0.0.0", COORDINATOR[1])) as server:
        while True:
            connection, _ = server.accept()
            with connection, ExitStack() as worker_stack:
                tune(connection)
                algorithm = recv_msg(connection)["algorithm"]
                if algorithm not in ALGORITHMS:
                    raise ValueError(f"Unknown algorithm {algorithm!r}")
                A, _ = recv_array(connection)
                B, _ = recv_array(connection)
                controls = [
                    worker_stack.enter_context(connect((host, WORKER_PORT)))
                    for host, _ in peers
                ]
                start = time.perf_counter()
                result, details = distribute(algorithm, controls, peers, A, B)
                for control in controls:
                    send_msg(control, {"algorithm": "done"})
                seconds = time.perf_counter() - start
                send_array(connection, result, server_seconds=seconds, details=details)
                del A, B, result


def multiply_in_docker(algorithm, A, B, _worker_cpus):
    from protocol import recv_array, send_array, send_msg

    with connect(COORDINATOR) as connection:
        send_msg(connection, {"algorithm": algorithm})
        send_array(connection, A)
        send_array(connection, B)
        # Slurm limits the job. A baseline computation can exceed SOCKET_TIMEOUT.
        connection.settimeout(None)
        result, header = recv_array(connection)
    return result, header["server_seconds"], header["details"]


def docker(*args, capture=False, check=True, quiet=False):
    return subprocess.run(
        ["docker", *args], check=check, text=True,
        stdout=subprocess.PIPE if capture else subprocess.DEVNULL if quiet else None,
        stderr=subprocess.DEVNULL if quiet else None,
    )


def terminate(signum, _frame):
    raise SystemExit(128 + signum)


def launch(results, workers, mode, algorithm):
    if not pending_indices(results, mode, workers, execution="docker", algorithm=algorithm):
        print(f"All Docker {mode} {algorithm} trials with {workers} workers are complete in {results}.")
        return

    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != workers + 2:
        raise RuntimeError(f"Expected {workers + 2} allocated CPUs, found {len(cpus)}")

    endpoint = os.environ.get("DOCKER_HOST") or docker(
        "context", "inspect", "--format", "{{.Endpoints.docker.Host}}", capture=True,
    ).stdout.strip()
    if not endpoint.startswith("unix://"):
        raise RuntimeError("Use a local Docker daemon on the allocated Slurm compute node.")
    docker("info", capture=True)

    checkout = Path(__file__).resolve().parents[1]
    image = os.environ.get("BENCHMARK_DOCKER_IMAGE")
    if image is None:
        image = docker("build", "--quiet", str(checkout / "hpc_benchmarks"), capture=True).stdout.strip()
    image = docker("image", "inspect", "--format", "{{.Id}}", image, capture=True).stdout.strip()
    job_id = os.environ.get("SLURM_JOB_ID", "")
    network = f"csc4770-{job_id or 'local'}-{uuid.uuid4().hex[:8]}"
    results.mkdir(parents=True, exist_ok=True)
    print(f"Docker image {image}, network {network}, allocated CPUs {cpus}", flush=True)
    signal.signal(signal.SIGTERM, terminate)
    containers = []

    def start(role, cpu, memory, *arguments, detached=True, extra=()):
        name = f"{network}-{role}"
        containers.append(name)
        options = ["--detach"] if detached else []
        docker(
            "run", *options, "--init", "--name", name, "--network", network,
            "--network-alias", role, "--cpuset-cpus", str(cpu), "--memory", memory,
            "--env", f"BENCHMARK_CPU={cpu}",
            "--user", f"{os.getuid()}:{os.getgid()}",
            "--mount", f"type=bind,src={checkout / 'code'},dst=/project/code,readonly",
            "--mount", f"type=bind,src={checkout / 'hpc_benchmarks'},dst=/project/hpc_benchmarks,readonly",
            *extra, image, *arguments,
        )

    try:
        docker("network", "create", "--internal", network)
        for rank, cpu in enumerate(cpus[2:]):
            start(f"worker-{rank}", cpu, "1152m", "worker")
        start("coordinator", cpus[1], "8g", "coordinator", str(workers))
        start(
            "input", cpus[0], "6g", "input", "/results", str(workers), mode, algorithm,
            detached=False,
            extra=(
                "--mount", f"type=bind,src={results.resolve()},dst=/results",
                "--env", f"SLURM_JOB_ID={job_id}",
                "--env", f"BENCHMARK_HOSTNAME={socket.gethostname()}",
                "--env", f"BENCHMARK_CPU_IDS={','.join(map(str, cpus))}",
            ),
        )
    except Exception:
        for name in containers:
            print(f"Docker logs for {name}", flush=True)
            docker("logs", "--tail", "20", name, check=False)
        raise
    finally:
        if containers:
            docker("rm", "--force", *containers, check=False, quiet=True)
        docker("network", "rm", network, check=False, quiet=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    roles = parser.add_subparsers(dest="role", required=True)
    roles.add_parser("worker")
    coordinator = roles.add_parser("coordinator")
    coordinator.add_argument("workers", type=int, choices=WORKER_COUNTS)
    for role in ("launch", "input"):
        command = roles.add_parser(role)
        command.add_argument("results", type=Path)
        command.add_argument("workers", type=int, choices=WORKER_COUNTS)
        command.add_argument("mode", choices=MODES)
        command.add_argument("algorithm", choices=ALGORITHMS)
    args = parser.parse_args()
    if args.role != "launch":
        cpu = int(os.environ["BENCHMARK_CPU"])
        if os.sched_getaffinity(0) != {cpu}:
            raise RuntimeError(f"Docker did not pin the {args.role} container to CPU {cpu}")
    if args.role == "worker":
        serve_container_worker()
    elif args.role == "coordinator":
        serve_coordinator(args.workers)
    elif args.role == "launch":
        launch(args.results, args.workers, args.mode, args.algorithm)
    else:
        pending = pending_indices(args.results, args.mode, args.workers, execution="docker", algorithm=args.algorithm)
        for index in pending:
            run_case(args.results, args.workers, index, docker_multiply=multiply_in_docker,
                     selected_algorithm=args.algorithm)


if __name__ == "__main__":
    main()
