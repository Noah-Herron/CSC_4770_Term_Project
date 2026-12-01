# Tree vs chain broadcast selector

Phase 1 of the plan: broadcast only, no SUMMA yet. The master (rank 0) sends a message
to N workers along a **binomial tree**, a **k-nomial tree**, or a **segmented chain**.
A selector picks one for a given message size and worker count.

## Files

| File | What it does |
|---|---|
| `topology.py` | Builds the trees and chain (who forwards to whom). |
| `broadcast.py` | The engine. Workers connect directly to each other on `PEER_PORT` (7000) and forward each segment as soon as it arrives. Also has the ping-pong calibration. |
| `selector.py` | Cost model (alpha/beta), the best chain segment count, table lookup, `choose()`. |
| `bcast_bench.py` | Command line tool: `calibrate`, `choose`, `run`, `sweep`, `analyze`. |
| `tests/test_broadcast.py` | Topology checks, model checks, and real loopback broadcasts. |

`app.py` adds three endpoints: `POST /broadcast`, `POST /calibrate` and `GET /selector`.
Workers also handle the `bcast` and `pingpong` jobs. The matrix endpoints are unchanged.

## Workflow

```bash
docker compose up --build -d
python bcast_bench.py calibrate                      # alpha/beta -> data/calibration.json
python bcast_bench.py sweep --repeat 3               # resumable; Ctrl-C and re-run to continue
python bcast_bench.py analyze                        # crossover per worker count -> data/bcast_table.json
python bcast_bench.py choose --workers 8 --size 4M   # what auto would pick now
python bcast_bench.py run --workers 8 --size 4M      # topology=auto
```

## How `auto` decides

1. **Measured table** (`data/bcast_table.json`, written by `analyze`). Used if it has the
   same worker count and a size within 2x of the request.
2. **Cost model** otherwise. With P = workers + 1 and n = bytes:
   - binomial: `ceil(log2 P) * (alpha + n*beta)`
   - k-nomial: `ceil(log_k P) * (alpha + (k-1)*n*beta)`
   - chain with s segments: `(P - 2 + s) * (alpha + n*beta/s)`, with `s* = sqrt((P-2)*n*beta/alpha)`

The time for one trial runs from when the root starts sending until the last worker
acknowledges the whole message. Every message is checked with a CRC.

## Known limitation: one machine

The model assumes every link has its own bandwidth. When all containers share one
host's CPUs, every topology moves the same total (P-1)*n bytes through the same
CPUs. So the chain's predicted advantage mostly disappears, and the measured table
is the one to trust. Comparing runs on one host and on several hosts is a natural
next experiment.
