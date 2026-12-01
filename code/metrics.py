"""Per-process measurements for the paper: bytes on the wire, time in matrix math, flops, memory.

Counters are process-wide and only ever grow; take a snapshot() before a request and subtract
it afterwards. Every network send/receive in protocol.py and broadcast.py is counted, and every
matrix product goes through matmul(), whichever algorithm is running.
"""

import threading
import time

_lock = threading.Lock()
_counters = {"bytes_sent": 0, "bytes_received": 0, "compute_seconds": 0.0, "flops": 0, "matmuls": 0}


def add(key, value):
    with _lock:
        _counters[key] += value


def snapshot():
    with _lock:
        return dict(_counters)


def delta(before, after=None):
    after = after or snapshot()
    return {key: after[key] - before[key] for key in after}


def matmul(a, b):
    """a @ b, counting its time and floating-point operations (2*m*k*n)."""
    started = time.perf_counter()
    result = a @ b
    elapsed = time.perf_counter() - started
    m, k = a.shape if a.ndim == 2 else (1, a.shape[0])
    n = b.shape[1] if b.ndim == 2 else 1
    with _lock:
        _counters["compute_seconds"] += elapsed
        _counters["flops"] += 2 * m * k * n
        _counters["matmuls"] += 1
    return result


def rss_mb():
    """Resident memory of this process in MB (Linux /proc; containers are Linux)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


class PeakMemory:
    """Samples resident memory in the background; peak() is the highest seen since start."""

    def __init__(self, interval=0.02):
        self.interval = interval
        self.baseline = rss_mb()
        self._peak = self.baseline
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.wait(self.interval):
            value = rss_mb()
            if value > self._peak:
                self._peak = value

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1)
        self._peak = max(self._peak, rss_mb())
        return self.baseline, self._peak


class Session:
    """What one worker did for one request: started on the first job message, reported at 'done'."""

    def __init__(self):
        self.started = time.perf_counter()
        self.before = snapshot()
        self.memory = PeakMemory()

    def report(self, host=None):
        baseline, peak = self.memory.stop()
        used = delta(self.before)
        active = time.perf_counter() - self.started
        return {
            "host": host,
            "active_seconds": active,
            "compute_seconds": used["compute_seconds"],
            "other_seconds": max(0.0, active - used["compute_seconds"]),  # communication, waiting, (de)serialising
            "flops": used["flops"],
            "matmuls": used["matmuls"],
            "bytes_sent": used["bytes_sent"],
            "bytes_received": used["bytes_received"],
            "baseline_rss_mb": baseline,
            "peak_rss_mb": peak,
        }