"""Run one project algorithm on pinned worker processes over loopback TCP."""

import multiprocessing
import os
import socket
import sys
import time
from contextlib import ExitStack
from pathlib import Path

# Use the application's existing script-style imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from binary_algorithms import (
    run_baseline_master, run_baseline_worker, run_kstream_master, run_kstream_worker,
    run_summa_master, run_summa_worker,
)
from broadcast import PeerListener
from protocol import SOCKET_TIMEOUT, recv_msg, send_msg
from summa import BLOCK_SIZE, get_grid_dims
from summa2d import plan_grid, run_summa2d_master, run_summa2d_worker

HOST = "127.0.0.1"


def tune(connection):
    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    connection.settimeout(SOCKET_TIMEOUT)


def serve_worker(connection, listener):
    while True:
        connection.settimeout(None)
        job = recv_msg(connection)
        connection.settimeout(SOCKET_TIMEOUT)
        algorithm = job["algorithm"]
        if algorithm == "done":
            return
        if algorithm == "baseline":
            run_baseline_worker(connection, job)
        elif algorithm == "summa":
            run_summa_worker(connection, job)
        elif algorithm == "kstream":
            run_kstream_worker(connection)
        elif algorithm == "summa2d":
            run_summa2d_worker(connection, job, listener)
        else:
            raise ValueError(f"Unknown worker command {algorithm!r}")


def run_worker(address, rank, cpu):
    os.sched_setaffinity(0, {cpu})
    listener = PeerListener(port=0, host=HOST)
    try:
        with socket.create_connection(address, timeout=SOCKET_TIMEOUT) as connection:
            tune(connection)
            send_msg(connection, {"rank": rank, "peer_port": listener.port})
            serve_worker(connection, listener)
    finally:
        listener.close()


def distribute(algorithm, connections, peers, A, B):
    rows, cols = get_grid_dims(len(connections), A.shape[0], B.shape[1])
    if algorithm == "summa2d_auto":
        rows, cols, _ = plan_grid(len(connections), A.shape[0], B.shape[1])
    if rows * cols != len(connections):
        raise ValueError(f"{algorithm} would use {rows * cols} of {len(connections)} workers")

    if algorithm == "summa":
        return run_summa_master(connections, A, B), {"grid": [rows, cols], "block_size": BLOCK_SIZE}
    if algorithm == "summa2d_auto":
        result, details = run_summa2d_master(connections, peers, A, B, topology="auto")
        return result, {key: details[key] for key in ("grid", "block_size", "broadcasts_by_topology")}
    if algorithm == "kstream":
        return run_kstream_master(connections, A, B), {}
    if algorithm == "baseline":
        return run_baseline_master(connections, A, B), {}
    raise ValueError(f"Unknown algorithm {algorithm!r}")


def multiply(algorithm, A, B, worker_cpus):
    context = multiprocessing.get_context("spawn")
    workers = []
    with ExitStack() as stack:
        server = stack.enter_context(socket.create_server((HOST, 0)))
        server.settimeout(SOCKET_TIMEOUT)
        try:
            for rank, cpu in enumerate(worker_cpus):
                worker = context.Process(target=run_worker, args=(server.getsockname(), rank, cpu))
                worker.start()
                workers.append(worker)

            connections = [None] * len(workers)
            peers = [None] * len(workers)
            for _ in workers:
                connection, _ = server.accept()
                stack.enter_context(connection)
                tune(connection)
                ready = recv_msg(connection)
                rank = ready["rank"]
                if rank not in range(len(workers)) or connections[rank] is not None:
                    raise RuntimeError(f"Unexpected worker rank {rank}")
                connections[rank] = connection
                peers[rank] = (HOST, ready["peer_port"])

            start = time.perf_counter()
            result, details = distribute(algorithm, connections, peers, A, B)
            for connection in connections:
                send_msg(connection, {"algorithm": "done"})
            seconds = time.perf_counter() - start

            for worker in workers:
                worker.join(timeout=SOCKET_TIMEOUT)
                if worker.exitcode != 0:
                    raise RuntimeError(f"Worker {worker.pid} did not exit successfully ({worker.exitcode})")
            return result, seconds, details
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.kill()
            for worker in workers:
                worker.join()
