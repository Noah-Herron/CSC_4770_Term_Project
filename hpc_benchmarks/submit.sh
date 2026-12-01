#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mode=full
dry_run=false
while (($#)); do
    case $1 in
        --smoke) mode=smoke ;;
        --pilot) mode=pilot ;;
        --dry-run) dry_run=true ;;
        *) echo "Usage: $0 [--smoke | --pilot] [--dry-run]" >&2; exit 2 ;;
    esac
    shift
done

results=${BENCHMARK_RESULTS_DIR:-"$root/results/$mode"}
[[ $results = /* ]] || results="$PWD/$results"
python=${BENCHMARK_PYTHON:-"$root/.venv/bin/python"}
if [[ $dry_run == true && ! -x $python && -z ${BENCHMARK_PYTHON:-} ]]; then
    python=python3
fi
python=$(command -v -- "$python") || { echo "Create .venv or set BENCHMARK_PYTHON first." >&2; exit 1; }
[[ $python = /* ]] || python="$PWD/$python"

cd -- "$root"
plan=$("$python" benchmark.py plan "$results" --mode "$mode")
if [[ -z $plan ]]; then
    echo "All $mode trials are complete in $results."
    exit 0
fi
if [[ $dry_run == false ]]; then
    "$python" -c 'import numpy' || { echo "Install requirements.txt first." >&2; exit 1; }
    command -v sbatch >/dev/null || { echo "Run this script on a Slurm login node with sbatch available." >&2; exit 1; }
fi

while read -r workers; do
    name="matmul-$mode-w$workers"
    command=(sbatch --parsable --job-name="$name" --chdir="$root" --cpus-per-task="$((workers + 1))"
        "$root/benchmark.slurm" "$results" "$workers" "$python" "$mode")
    if [[ $dry_run == true ]]; then
        printf '%q ' "${command[@]}"
        printf '\n'
    else
        mkdir -p -- "logs/$name" "$results"
        job_id=$("${command[@]}")
        printf '%s submitted as %s\n' "$name" "$job_id"
    fi
done <<< "$plan"
