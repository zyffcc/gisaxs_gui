#!/bin/bash
# Train a family's network on one GPU; resumes from OUT/last.pt when requeued.
#   sbatch train.sbatch CODE_DIR DATA_DIR OUT [extra train.py arguments]
#SBATCH --partition=maxgpu,allgpu
#SBATCH --constraint=A100|H100|L40S|V100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --job-name=ml2d_train
#SBATCH --output=logs/%x_%j.log
set -euo pipefail
CODE=$1 DATA=$2 OUT=$3
shift 3
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${ML2D_PYTHON:-/software/jupyter/.conda/envs/pytorch-2.10.0/bin/python}
cd "$CODE"
echo "host $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start $(date -Is)"
$PY tools/ml2d/train.py --data "$DATA" --out "$OUT" --device cuda "$@"
echo "done $(date -Is)"
