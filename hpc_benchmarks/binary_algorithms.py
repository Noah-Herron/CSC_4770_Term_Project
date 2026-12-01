"""Binary matrix transport for the three algorithms whose application path uses JSON."""

import numpy as np

from kstream import TILE_SIZE, build_tiles, streamk_assignments
from protocol import recv_array, recv_msg, send_array, send_msg
from summa import BLOCK_SIZE, bounds, get_grid_dims

CHUNK_ROWS = 2


def run_baseline_master(connections, A, B):
    chunks = []
    batch_size = CHUNK_ROWS * len(connections)
    for batch_start in range(0, A.shape[0], batch_size):
        starts = range(batch_start, min(batch_start + batch_size, A.shape[0]), CHUNK_ROWS)
        batch = list(zip(connections, starts))
        for connection, start_row in batch:
            send_msg(connection, {"algorithm": "baseline", "start_row": start_row})
            send_array(connection, A[start_row:start_row + CHUNK_ROWS])
            send_array(connection, B)
        for connection, _ in batch:
            chunk, header = recv_array(connection)
            chunks.append((header["start_row"], chunk))
    chunks.sort(key=lambda entry: entry[0])
    return np.concatenate([chunk for _, chunk in chunks], axis=0)


def run_baseline_worker(connection, job):
    A_chunk, _ = recv_array(connection)
    B, _ = recv_array(connection)
    send_array(connection, A_chunk @ B, start_row=job["start_row"])


def run_summa_master(connections, A, B):
    rows, cols = get_grid_dims(len(connections), A.shape[0], B.shape[1])
    active_workers = connections[: rows * cols]

    # 1. Initialize each worker with its local C block dimensions
    for rank, conn in enumerate(active_workers):
        i, j = divmod(rank, cols)
        top, bottom = bounds(A.shape[0], rows, i)
        left, right = bounds(B.shape[1], cols, j)
        send_msg(conn, {
            "algorithm": "summa",
            "shape": [bottom - top, right - left],
        })

    # 2. Step through the inner dimension in panels of width BLOCK_SIZE
    for start in range(0, A.shape[1], BLOCK_SIZE):
        end = min(start + BLOCK_SIZE, A.shape[1])

        # Slice the current step's row panels of A and column panels of B
        a_panels = [
            A[bounds(A.shape[0], rows, i)[0] : bounds(A.shape[0], rows, i)[1], start:end]
            for i in range(rows)
        ]
        b_panels = [
            B[start:end, bounds(B.shape[1], cols, j)[0] : bounds(B.shape[1], cols, j)[1]]
            for j in range(cols)
        ]

        # Broadcast panel A[i] across row i and panel B[j] down column j
        for rank, conn in enumerate(active_workers):
            i, j = divmod(rank, cols)
            send_msg(conn, {"command": "step"})
            send_array(conn, a_panels[i])
            send_array(conn, b_panels[j])

        # Wait for all workers to finish the outer-product update for this step
        for conn in active_workers:
            recv_msg(conn)

    # 3. Collect the completed C blocks and assemble the final matrix
    C = np.empty((A.shape[0], B.shape[1]))
    for rank, conn in enumerate(active_workers):
        send_msg(conn, {"command": "finish"})
        i, j = divmod(rank, cols)
        top, bottom = bounds(A.shape[0], rows, i)
        left, right = bounds(B.shape[1], cols, j)
        C[top:bottom, left:right], _ = recv_array(conn)

    return C


def run_summa_worker(connection, job):
    C = np.zeros(job["shape"], dtype=np.float64)
    while True:
        msg = recv_msg(connection)
        if msg["command"] == "step":
            A_panel, _ = recv_array(connection)
            B_panel, _ = recv_array(connection)
            C += A_panel @ B_panel
            send_msg(connection, "OK")
        elif msg["command"] == "finish":
            send_array(connection, C)
            return
        else:
            raise ValueError(f"Unknown SUMMA command: {msg['command']}")


def run_kstream_master(connections, A, B):
    tiles = build_tiles(A.shape[0], B.shape[1], TILE_SIZE)
    worker_jobs = streamk_assignments(tiles, A.shape[1], len(connections))
    pending = [iter(jobs) for jobs in worker_jobs]
    C = np.zeros((A.shape[0], B.shape[1]), dtype=np.float64)

    while True:
        batch = []
        for connection, jobs in zip(connections, pending):
            assignment = next(jobs, None)
            if assignment is None:
                continue
            tile_index, k_start, k_end = assignment
            _, _, r0, r1, c0, c1 = tiles[tile_index]
            # Slice K here so partial-tile jobs do not transmit unused data.
            send_msg(connection, {"algorithm": "kstream"})
            send_array(connection, A[r0:r1, k_start:k_end])
            send_array(connection, B[k_start:k_end, c0:c1])
            batch.append((connection, tile_index))

        if not batch:
            break

        # Dispatch the entire batch before collecting, like the baseline.
        for connection, tile_index in batch:
            _, _, r0, r1, c0, c1 = tiles[tile_index]
            partial, _ = recv_array(connection)
            C[r0:r1, c0:c1] += partial

    return C


def run_kstream_worker(connection):
    A_block, _ = recv_array(connection)
    B_block, _ = recv_array(connection)
    send_array(connection, A_block @ B_block)
