#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mode=full
dry_run=false
no_baseline=false
while (($#)); do
    case $1 in
        --smoke) mode=smoke ;;
        --pilot) mode=pilot ;;
        --dry-run) dry_run=true ;;
        --no-baseline) no_baseline=true ;;
        *) echo "Usage: $0 [--smoke | --pilot] [--dry-run] [--no-baseline]" >&2; exit 2 ;;
    esac
    shift
done

results=${BENCHMARK_RESULTS_DIR:-"$root/results/$mode"}
[[ $results = /* ]] || results="$PWD/$results"
python=${BENCHMARK_PYTHON:-}
if [[ $python == */* && $python != /* ]]; then
    python="$PWD/$python"
fi
if [[ $dry_run == false ]]; then
    command -v sbatch >/dev/null || { echo "Run this script on a Slurm login node with sbatch available." >&2; exit 1; }
fi

for workers in 4 8 16; do
    name="matmul-$mode-w$workers"
    command=(sbatch --parsable --job-name="$name" --chdir="$root" --cpus-per-task="$((workers + 1))"
        "$root/benchmark.slurm" "$results" "$workers" "$python" "$mode" "$no_baseline")
    if [[ $dry_run == true ]]; then
        printf '%q ' "${command[@]}"
        printf '\n'
    else
        mkdir -p -- "logs/$name" "$results"
        job_id=$("${command[@]}")
        printf '%s submitted as %s\n' "$name" "$job_id"
    fi
done
