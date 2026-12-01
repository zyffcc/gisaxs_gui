#!/bin/bash
# One array task = a range of shards of one data set on one GPU (the forward model runs in PyTorch).
#   sbatch --array=0-N simulate.sbatch CODE_DIR SUBSTRATE OUT COUNT SEED SHARDS_PER_TASK
#SBATCH --partition=maxgpu,allgpu
#SBATCH --constraint=A100|H100|L40S|V100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=0-08:00:00
#SBATCH --requeue
#SBATCH --job-name=ml2d_sim
#SBATCH --output=logs/%x_%A_%a.log
set -euo pipefail
CODE=$1 SUBSTRATE=$2 OUT=$3 COUNT=$4 SEED=$5 PER=$6
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${ML2D_PYTHON:-/software/jupyter/.conda/envs/pytorch-2.10.0/bin/python}
cd "$CODE"
FIRST=$((SLURM_ARRAY_TASK_ID * PER))
echo "host $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) task $SLURM_ARRAY_TASK_ID shards $FIRST+$PER start $(date -Is)"
$PY tools/ml2d/simulate.py --substrate "$SUBSTRATE" --count "$COUNT" --seed "$SEED" --out "$OUT" --shard 500 \
    --first-shard "$FIRST" --shards "$PER" --device cuda
echo "done $(date -Is)"
