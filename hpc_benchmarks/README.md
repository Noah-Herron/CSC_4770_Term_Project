# Slurm matrix multiplication benchmark

The full suite measures **50 runs per algorithm, matrix size, and worker count**. It covers 100, 1000, 2500, 5000, 7500, and 10000 square matrices with 4, 8, and 16 workers. The complete suite produces **3,600 timings**.

| Experiment | Algorithm |
| --- | --- |
| Original SUMMA | `summa` |
| Group SUMMA | `summa2d_auto` |
| K-stream | `kstream` |
| Row-chunk baseline | `baseline` |

## Docker benchmark on Slurm

From `hpc_benchmarks/` on the HPC login node, submit all 12 independent jobs with one command.

```bash
./submit.sh --docker
```

Each file in `jobs/` defines one worker count and algorithm. The launcher submits each file separately and applies the shared Slurm settings. Slurm can schedule the jobs concurrently as resources allow. Use `./submit.sh --docker --dry-run` to preview the 12 submissions, or `./submit.sh --docker --workers 4 --algorithm summa --smoke` to check a single combination on the cluster. Use `--no-baseline` to submit the nine other jobs.

The Docker jobs require an approved local Docker daemon on each allocated compute node. They build the benchmark image on that node by default. Set `BENCHMARK_DOCKER_IMAGE` to an image built with this directory's Dockerfile and already available on the compute node to run without building there. Python and NumPy run inside the containers. The Slurm script uses Spack Python to launch them.

Each Slurm job places the matrix input and verification service, a coordinator that splits the work and aggregates results, and 4, 8, or 16 multiplication containers on one compute node. The services exchange matrices over TCP on a private Docker bridge. Every container has its own allocated CPU slot, so the jobs request 6, 10, or 18 slots. Timings include worker dispatch and aggregation and exclude image builds, container startup, input upload, result download, and NumPy verification.

Docker trial files go under `results/docker-full` or `results/docker-smoke`, with a subdirectory for each worker count and algorithm. Rerun the same command after a job stops to resume that combination. The launcher also reuses compatible timings saved by the earlier Docker runner.

```bash
python3 benchmark.py summarize results/docker-full --allow-incomplete
```

The report records the execution environment and Slurm job ID. Baseline speedups compare runs with the same worker count, matrix size, and seed. Independently scheduled runs can land on different nodes, so keep the recorded hostnames when interpreting those ratios.

## SingularityCE benchmark on Slurm

If SingularityCE meets your course requirements, prepare the image and pinned NumPy package once from `hpc_benchmarks/` on an allocated compute node.

```bash
spack load singularityce@4.3.3
mkdir -p .singularity/packages
singularity pull .singularity/python.sif docker://python:3.13-slim
singularity exec --cleanenv --bind "$PWD:/benchmark" .singularity/python.sif \
    python -m pip install --target /benchmark/.singularity/packages -r /benchmark/requirements.txt
```

Then, from the login node, submit one smoke job using the class account. After it passes, submit the full suite.

```bash
SBATCH_ACCOUNT=ai4200-001-2026f ./submit.sh --singularity --workers 4 --algorithm summa2d_auto --smoke
SBATCH_ACCOUNT=ai4200-001-2026f ./submit.sh --singularity
python3 benchmark.py summarize results/singularity-full --allow-incomplete
```

The launcher submits the same 12 worker count and algorithm combinations. It starts separate SingularityCE containers for input, coordination, and multiplication. They communicate over TCP on the compute node's loopback interface with dynamically assigned ports. Results record `execution=singularity` and go under `results/singularity-full` or `results/singularity-smoke`.

## Run on the cluster

The commands in this section run the process benchmark. A full submission queues three jobs. Each job runs all four algorithms for every trial of its worker count.

Put the repository on a filesystem shared by the Slurm login and compute nodes. Keep `hpc_benchmarks/` alongside `code/` so the benchmark can import the shared modules. Run the commands below from `hpc_benchmarks/`.

Use an Impulse CPU partition available to your account. Run `sinfo -o '%P %a %l %c %m %G'` on the login node to see partition names, limits, and GPU resources. If the default partition is suitable, use the commands below as shown. Otherwise, set `SBATCH_PARTITION` to the CPU partition name before submitting. If your CPU allocation uses a different account, set `SBATCH_ACCOUNT` to that account.

Run the submit script directly on the login node. Inside each allocation, the batch script clears prior Spack loads and loads `python@3.13.11`. The jobs use `hpc_benchmarks/venv` in the shared checkout. A lock lets one job at a time create the venv if needed and install the NumPy version in `requirements.txt`.

```bash
./submit.sh --dry-run
./submit.sh --smoke
```

The smoke jobs run the four algorithms once on 100 × 100 matrices for each worker count. Check their Slurm logs or summarize the 12 results after completion.

```bash
python3 benchmark.py summarize results/smoke --mode smoke
./submit.sh --pilot
```

The pilot runs one 10000 × 10000 trial per worker count. It checks the configured memory and wall time on your cluster. The baseline sends B once for each two-row chunk, so at size 10000 it sends about **4 TB** of matrix B data over loopback in a single trial. Use the pilot's timings and Slurm accounting to estimate total runtime and adjust the allocation if needed. Smoke and pilot results have their own directories.

```bash
./submit.sh
# After the three jobs finish
python3 benchmark.py summarize results/full
```

`submit.sh` requests 32 GB memory and a 24-hour limit for each CPU-only job. One Slurm task runs a coordinator and separate worker processes on one node. The figure's container counts become worker-process counts, with TCP loopback carrying messages.

| Worker processes | CPU slots for workers | CPU slot for coordinator | Total requested |
| ---: | ---: | ---: | ---: |
| 4 | 4 | 1 | 5 |
| 8 | 8 | 1 | 9 |
| 16 | 16 | 1 | 17 |

Each worker is pinned to one CPU slot. The coordinator gets a separate slot so its communication and result assembly do not compete with a worker for CPU time. Slurm's `--threads-per-core=1` uses one hardware thread per physical core. The NumPy settings limit BLAS to one software thread per process.

The Slurm runner sets 50 repetitions for every matrix size and worker count. The repository's `code/experiment_handler.py` uses the HTTP service and counts total experiments with `--runs`. This Slurm suite uses the six square sizes above and checks every result against NumPy.

Each job starts one trial at a time as an `srun` step inside its existing allocation. Up to three trials can run at once if all three jobs are active. The 24-hour limit applies to the entire job. Set `SBATCH_TIMELIMIT` at submission if your partition allows a longer job.

Set `BENCHMARK_PYTHON` to the interpreter of an existing environment with NumPy installed to use it directly. For compute nodes with restricted package access, pip can install from a shared wheel directory using `PIP_NO_INDEX=1` and `PIP_FIND_LINKS`. The summary commands can use the login node's system Python 3.8 or newer.

Set `BENCHMARK_RESULTS_DIR` for a separate result directory. Logs are under `logs/matmul-<mode>-w<count>/`. A trial saves its result after all four algorithms pass verification. If a job times out or fails, wait for the prior jobs for that mode to stop, then rerun the same submit command. The three jobs check their own progress, skip completed trials, and exit immediately if their worker count is already done.

## Compare the results

To finish the three faster algorithms after stopping the original jobs, wait until all original jobs have stopped, then run `bash ./submit_remaining.sh`. It submits three jobs using `results/full`, keeps completed four-algorithm trials, and runs SUMMA, group SUMMA, and K-stream for unfinished trials. An interrupted trial has no saved result until all its algorithms finish, so the three algorithms will rerun for that trial. Rerun the same command after a timeout to resume.

Run `python3 benchmark.py summarize results/full --allow-incomplete` after the jobs finish. The CSVs include the baseline timings already saved. Missing baseline results have empty speedup fields, and `paired_baseline_runs` gives the number of paired ratios used for each median. `missing.csv` identifies trials without a baseline. Without `--allow-incomplete`, the summarizer reports an incomplete suite and exits with status 1.

- `runs.csv` contains each verified time, seed, position in the execution order, and paired speedup against baseline.
- `summary.csv` reports count, median, and quartiles for each algorithm, matrix size, and worker count. Its speedup is the median of the trial-level ratios `baseline seconds / algorithm seconds`.
- `missing.csv` lists unfinished trials. The summarizer exits with status 1 for an incomplete suite unless `--allow-incomplete` is passed.

All four algorithms in one trial use the same seeded FP64 inputs. The seed changes on the next trial, and algorithm order rotates. Timing starts after worker startup and includes partitioning, matrix transfer, computation, result assembly, and completion messages. Input generation and exact element-by-element checks against NumPy take place outside the timing. Each run uses small integer-valued FP64 inputs, so its dot products are exactly representable.

## Algorithm source and transport

The benchmark imports group SUMMA and its peer broadcasts directly from `code/`. It also uses the project's binary NumPy protocol, SUMMA grid and partition helpers, and K-stream tile and work-splitting helpers. The `binary_algorithms.py` file adapts original SUMMA, K-stream, and the baseline to that shared protocol. Original SUMMA keeps its 64-wide panels and coordinator fan-out, K-stream keeps its 64 × 64 tiles and K-share assignments, and the baseline keeps its two-row batches and sends a full copy of B for each job.
