#!/bin/bash -l
source ./benchmark.slurm "${1:?Submit this job with ./submit.sh}" 8 "" "$2" false "${3:-docker}" summa2d_auto
