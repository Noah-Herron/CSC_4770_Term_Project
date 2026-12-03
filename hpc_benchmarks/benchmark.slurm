#!/bin/bash -l

set -eo pipefail

if (($# < 5 || $# > 7)); then
    echo "Submit with ./submit.sh to set up log paths, Python, and the benchmark mode." >&2
    exit 2
fi
results=$1
workers=$2
python=$3
mode=$4
no_baseline=$5
execution=${6:-process}
algorithm=${7:-}
options=()
if [[ $no_baseline == true ]]; then
    options+=(--no-baseline)
fi

spack unload -a
unset PYTHONPATH PYTHONHOME
spack load python@3.13.11
if [[ $execution == singularity ]]; then
    spack load singularityce@4.3.3
fi
set -u

if [[ $execution != process ]]; then
    command -v "$execution" >/dev/null || { echo "$execution is required on the allocated compute node." >&2; exit 1; }
    exec srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:?}" --cpu-bind=threads \
        python3 -u docker_runtime.py launch "$results" "$workers" "$mode" "$algorithm" --execution "$execution" </dev/null
fi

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
