#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mode=full
dry_run=false
no_baseline=false
execution=process
service_cpus=1
worker_counts=(4 8 16)
algorithms=(summa summa2d_auto kstream baseline)
selected_algorithm=
while (($#)); do
    case $1 in
        --smoke) mode=smoke ;;
        --pilot) mode=pilot ;;
        --dry-run) dry_run=true ;;
        --no-baseline) no_baseline=true ;;
        --docker) execution=docker; service_cpus=2 ;;
        --singularity) execution=singularity; service_cpus=2 ;;
        --workers)
            case ${2:-} in
                4|8|16) worker_counts=("$2"); shift ;;
                *) echo "--workers requires 4, 8, or 16." >&2; exit 2 ;;
            esac ;;
        --algorithm)
            case ${2:-} in
                summa|summa2d_auto|kstream|baseline) selected_algorithm=$2; shift ;;
                *) echo "--algorithm requires summa, summa2d_auto, kstream, or baseline." >&2; exit 2 ;;
            esac ;;
        *) echo "Usage: $0 [--smoke | --pilot] [--dry-run] [--no-baseline] [--docker | --singularity] [--workers N] [--algorithm NAME]" >&2; exit 2 ;;
    esac
    shift
done

run_name=$mode
if [[ $execution != process ]]; then
    run_name="$execution-$mode"
    if [[ -n $selected_algorithm ]]; then
        if [[ $selected_algorithm == baseline && $no_baseline == true ]]; then
            echo "--algorithm baseline and --no-baseline cannot be combined." >&2
            exit 2
        fi
        algorithms=("$selected_algorithm")
    fi
else
    if [[ -n $selected_algorithm ]]; then
        echo "--algorithm requires --docker or --singularity." >&2
        exit 2
    fi
    algorithms=("")
fi
results=${BENCHMARK_RESULTS_DIR:-"$root/results/$run_name"}
[[ $results = /* ]] || results="$PWD/$results"
python=${BENCHMARK_PYTHON:-}
if [[ $python == */* && $python != /* ]]; then
    python="$PWD/$python"
fi
if [[ $dry_run == false ]]; then
    command -v sbatch >/dev/null || { echo "Run this script on a Slurm login node with sbatch available." >&2; exit 1; }
fi

batch_options=(
    --parsable --chdir="$root" --nodes=1 --ntasks=1
    --account="${SBATCH_ACCOUNT:-ms-ntherron42}"
    --threads-per-core="${SBATCH_THREADS_PER_CORE:-1}"
    --mem="${SBATCH_MEM_PER_NODE:-32G}" --time="${SBATCH_TIMELIMIT:-24:00:00}"
    --mail-user=ntherron42@tntech.edu --mail-type=FAIL
    --output="${SBATCH_OUTPUT:-logs/%x/%x_%j.out}"
    --error="${SBATCH_ERROR:-logs/%x/%x_%j.err}"
)

for workers in "${worker_counts[@]}"; do
    for algorithm in "${algorithms[@]}"; do
        if [[ $algorithm == baseline && $no_baseline == true ]]; then
            continue
        fi
        name="matmul-$run_name-w$workers${algorithm:+-$algorithm}"
        command=(sbatch "${batch_options[@]}" --job-name="$name" --cpus-per-task="$((workers + service_cpus))")
        if [[ $execution != process ]]; then
            command+=("$root/jobs/w$workers-$algorithm.slurm" "$results" "$mode" "$execution")
        else
            command+=("$root/benchmark.slurm" "$results" "$workers" "$python" "$mode" "$no_baseline")
        fi
        if [[ $dry_run == true ]]; then
            printf '%q ' "${command[@]}"
            printf '\n'
        else
            mkdir -p -- "logs/$name" "$results"
            job_id=$("${command[@]}")
            printf '%s submitted as %s\n' "$name" "$job_id"
        fi
    done
done
