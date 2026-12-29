#!/usr/bin/env bash
set -eo pipefail
if [[ ${HPC_MODULE-miniforge} != none ]]; then
    module load "${HPC_MODULE-miniforge}"
fi
if [[ ${HPC_ENV-packing} != none ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${HPC_ENV-packing}"
fi
set -u
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MPLBACKEND=Agg
exec python "$1" worker "$2" --indices "$3" --index "${SLURM_ARRAY_TASK_ID:?}"
