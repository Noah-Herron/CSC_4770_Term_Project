"""Launch one container benchmark job, or serve one of its container roles."""

import argparse
import json
import os
import signal
import socket
import subprocess
import tempfile
import time
import uuid
from contextlib import ExitStack, suppress
from pathlib import Path

from benchmark import ALGORITHMS, MODES, WORKER_COUNTS, pending_indices, run_case

COORDINATOR = ("coordinator", 6000)
WORKER_PORT = 6001
PEER_PORT = 7000
LOOPBACK = "127.0.0.1"


def publish_ports(path, *ports):
    destination = Path(path)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(ports))
    temporary.replace(destination)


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

    ready_file = os.environ.get("BENCHMARK_READY_FILE")
    host = LOOPBACK if ready_file else "0.0.0.0"
    listener = PeerListener(port=0 if ready_file else PEER_PORT, host=host)
    try:
        with socket.create_server((host, 0 if ready_file else WORKER_PORT)) as server:
            if ready_file:
                publish_ports(ready_file, server.getsockname()[1], listener.port)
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

    ready_file = os.environ.get("BENCHMARK_READY_FILE")
    if ready_file:
        worker_ports = json.loads(os.environ["BENCHMARK_WORKER_PORTS"])
        controls_to_connect = [(LOOPBACK, control) for control, _ in worker_ports]
        peers = [(LOOPBACK, peer) for _, peer in worker_ports]
    else:
        peers = [(f"worker-{rank}", PEER_PORT) for rank in range(workers)]
        controls_to_connect = [(host, WORKER_PORT) for host, _ in peers]
    endpoint = (LOOPBACK, 0) if ready_file else ("0.0.0.0", COORDINATOR[1])
    with socket.create_server(endpoint) as server:
        if ready_file:
            publish_ports(ready_file, server.getsockname()[1])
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
                    worker_stack.enter_context(connect(address))
                    for address in controls_to_connect
                ]
                start = time.perf_counter()
                result, details = distribute(algorithm, controls, peers, A, B)
                for control in controls:
                    send_msg(control, {"algorithm": "done"})
                seconds = time.perf_counter() - start
                send_array(connection, result, server_seconds=seconds, details=details)
                del A, B, result


def multiply_in_container(algorithm, A, B, _worker_cpus):
    from protocol import recv_array, send_array, send_msg

    port = os.environ.get("BENCHMARK_COORDINATOR_PORT")
    endpoint = (LOOPBACK, int(port)) if port else COORDINATOR
    with connect(endpoint) as connection:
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


def wait_for_ports(path, process):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Container for {path.stem} exited during startup ({process.returncode}).")
        if path.is_file():
            return json.loads(path.read_text())
        time.sleep(0.2)
    raise RuntimeError(f"Container for {path.stem} did not publish its TCP ports.")


def launch_singularity(results, workers, mode, algorithm, cpus):
    checkout = Path(__file__).resolve().parents[1]
    setup = checkout / "hpc_benchmarks" / ".singularity"
    image = setup / "python.sif"
    packages = setup / "packages"
    if not image.is_file() or not (packages / "numpy").is_dir():
        raise RuntimeError("Prepare .singularity/python.sif and .singularity/packages as described in README.md.")

    print(f"SingularityCE image {image}, allocated CPUs {cpus}", flush=True)
    with tempfile.TemporaryDirectory(prefix="csc4770-") as temporary:
        session = Path(temporary)
        container_options = [
            "--containall", "--no-eval",
            "--bind", f"{checkout / 'code'}:/project/code:ro",
            "--bind", f"{checkout / 'hpc_benchmarks'}:/project/hpc_benchmarks:ro",
            "--bind", f"{packages}:/packages:ro",
            "--bind", f"{session}:/discovery",
            "--pwd", "/project/hpc_benchmarks",
        ]
        environment = os.environ.copy()
        settings = {
            "PYTHONPATH": "/project/code:/packages",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "BLIS_NUM_THREADS": "1",
            "SUMMA2D_BLOCK": "256",
            "SUMMA2D_LOOKAHEAD": "2",
            "SLURM_JOB_ID": os.environ.get("SLURM_JOB_ID", ""),
            "BENCHMARK_HOSTNAME": socket.gethostname(),
            "BENCHMARK_CPU_IDS": ",".join(map(str, cpus)),
        }
        processes = []

        def start(cpu, args, extra=(), **variables):
            env = environment | {
                f"SINGULARITYENV_{name}": str(value)
                for name, value in (settings | variables | {"BENCHMARK_CPU": cpu}).items()
            }
            process = subprocess.Popen(
                ["taskset", "-c", str(cpu), "singularity", "exec", *container_options, *extra,
                 str(image), "python", "-u", "docker_runtime.py", *args],
                env=env, start_new_session=True,
            )
            processes.append(process)
            return process

        try:
            workers_ready = []
            for rank, cpu in enumerate(cpus[2:]):
                filename = f"worker-{rank}.json"
                process = start(cpu, ["worker"], BENCHMARK_READY_FILE=f"/discovery/{filename}")
                workers_ready.append((session / filename, process))
            worker_ports = [wait_for_ports(path, process) for path, process in workers_ready]
            coordinator = start(
                cpus[1], ["coordinator", str(workers)],
                BENCHMARK_READY_FILE="/discovery/coordinator.json",
                BENCHMARK_WORKER_PORTS=json.dumps(worker_ports),
            )
            port, = wait_for_ports(session / "coordinator.json", coordinator)
            driver = start(
                cpus[0], ["input", "/results", str(workers), mode, algorithm, "--execution", "singularity"],
                extra=("--bind", f"{results.resolve()}:/results"),
                BENCHMARK_COORDINATOR_PORT=port,
            )
            if driver.wait():
                raise RuntimeError(f"SingularityCE input container failed ({driver.returncode}).")
        finally:
            for process in processes:
                if process.poll() is None:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
            for process in processes:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def launch(results, workers, mode, algorithm, execution):
    if not pending_indices(results, mode, workers, execution=execution, algorithm=algorithm):
        print(f"All {execution} {mode} {algorithm} trials with {workers} workers are complete in {results}.")
        return

    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != workers + 2:
        raise RuntimeError(f"Expected {workers + 2} allocated CPUs, found {len(cpus)}")
    results.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, terminate)
    if execution == "singularity":
        launch_singularity(results, workers, mode, algorithm, cpus)
        return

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
    print(f"Docker image {image}, network {network}, allocated CPUs {cpus}", flush=True)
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
        command.add_argument("--execution", choices=("docker", "singularity"), default="docker")
    args = parser.parse_args()
    if args.role != "launch":
        cpu = int(os.environ["BENCHMARK_CPU"])
        if os.sched_getaffinity(0) != {cpu}:
            raise RuntimeError(f"The {args.role} container is not pinned to CPU {cpu}")
    if args.role == "worker":
        serve_container_worker()
    elif args.role == "coordinator":
        serve_coordinator(args.workers)
    elif args.role == "launch":
        launch(args.results, args.workers, args.mode, args.algorithm, args.execution)
    else:
        pending = pending_indices(args.results, args.mode, args.workers, execution=args.execution,
                                  algorithm=args.algorithm)
        for index in pending:
            run_case(args.results, args.workers, index, container_multiply=multiply_in_container,
                     selected_algorithm=args.algorithm, execution=args.execution)


if __name__ == "__main__":
    main()
