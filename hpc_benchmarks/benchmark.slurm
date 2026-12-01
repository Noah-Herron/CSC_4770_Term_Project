#!/usr/bin/env bash
#SBATCH --account=ms-ntherron42
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --threads-per-core=1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --mail-user=ntherron42@tntech.edu
#SBATCH --mail-type=FAIL
#SBATCH --output=logs/%x/%x_%j.out
#SBATCH --error=logs/%x/%x_%j.err

set -euo pipefail

if (($# != 4)); then
    echo "Submit with ./submit.sh to set up log paths, Python, and the benchmark mode." >&2
    exit 2
fi
results=$1
workers=$2
python=$3
mode=$4

plan=$("$python" benchmark.py plan "$results" --mode "$mode" --workers "$workers")
if [[ -z $plan ]]; then
    echo "All $mode trials with $workers workers are complete in $results."
    exit 0
fi

while read -r index; do
    srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:?}" --cpu-bind=threads \
        "$python" -u benchmark.py run "$results" "$workers" "$index" </dev/null
done <<< "$plan"
