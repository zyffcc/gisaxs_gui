#!/bin/bash
# One array task = one maxcpu node running a range of shards, one single-threaded process per core (the forward model
# is many small tensor operations: on CPU cores it is cheaper than on a GPU).
#   sbatch --array=0-N simulate_cpu.sbatch CODE_DIR SUBSTRATE OUT COUNT SEED SHARDS_PER_TASK [SHARD_SIZE=500]
#SBATCH --partition=maxcpu,allcpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=120G
#SBATCH --time=0-06:00:00
#SBATCH --requeue
#SBATCH --job-name=ml2d_simcpu
#SBATCH --output=logs/%x_%A_%a.log
set -uo pipefail
CODE=$1 SUBSTRATE=$2 OUT=$3 COUNT=$4 SEED=$5 PER=$6 SIZE=${7:-500}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${ML2D_PYTHON:-/software/jupyter/.conda/envs/pytorch-2.10.0/bin/python}
cd "$CODE"
FIRST=$((SLURM_ARRAY_TASK_ID * PER))
LAST=$((FIRST + PER - 1))
JOBS=${SLURM_CPUS_PER_TASK:-64}
echo "host $(hostname) cpus $JOBS task $SLURM_ARRAY_TASK_ID shards $FIRST-$LAST start $(date -Is)"
seq "$FIRST" "$LAST" | xargs -P "$JOBS" -I{} "$PY" tools/ml2d/simulate.py --substrate "$SUBSTRATE" --count "$COUNT" \
    --seed "$SEED" --out "$OUT" --shard "$SIZE" --first-shard {} --shards 1 --device cpu
echo "done $(date -Is)"
