#!/bin/bash -l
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

set -eo pipefail

if (($# != 5)); then
    echo "Submit with ./submit.sh to set up log paths, Python, and the benchmark mode." >&2
    exit 2
fi
results=$1
workers=$2
python=$3
mode=$4
no_baseline=$5
options=()
if [[ $no_baseline == true ]]; then
    options+=(--no-baseline)
fi

spack unload -a
unset PYTHONPATH PYTHONHOME
spack load python@3.13.11
set -u

plan=$(python3 benchmark.py plan "$results" --mode "$mode" --workers "$workers" "${options[@]}")
if [[ -z $plan ]]; then
    echo "All $mode trials with $workers workers are complete in $results."
    exit 0
fi

if [[ -z $python ]]; then
    venv="$PWD/venv"
    python="$venv/bin/python"
    mkdir -p -- "$venv"
    (
        # All three jobs share the environment on the cluster filesystem.
        flock -x 9
        if [[ ! -x $python ]]; then
            python3 -m venv "$venv"
        fi
        "$python" -m pip --disable-pip-version-check install -r requirements.txt
    ) 9>>"$venv/.setup.lock"
fi
"$python" -c 'import numpy' || { echo "Unable to import NumPy with $python." >&2; exit 1; }

while read -r index; do
    srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:?}" --cpu-bind=threads \
        "$python" -u benchmark.py run "$results" "$workers" "$index" "${options[@]}" </dev/null
done <<< "$plan"
