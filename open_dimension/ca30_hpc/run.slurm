#!/bin/bash
set -eo pipefail
if [[ "${HPC_MODULE:-miniforge}" != none ]]; then module load "${HPC_MODULE:-miniforge}"; fi
if [[ "${HPC_ENV:-packing}" != none ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${HPC_ENV:-packing}"
fi
set -u
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/ca30_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$NUMBA_CACHE_DIR"
cd "$1"
if [[ "$3" == collect ]]; then
    exec python collect.py "$2"
fi
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
args=()
if [[ "$3" == smoke ]]; then args+=(--smoke); fi
srun --exclusive -N1 -n1 python task.py "$SLURM_ARRAY_TASK_ID" "$2" "${args[@]}"
