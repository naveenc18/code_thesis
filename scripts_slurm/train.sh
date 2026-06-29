#!/bin/bash
#SBATCH -J TrainSingle
#SBATCH -p ls6
#SBATCH --gres=gpu:1
#SBATCH -t 48:00:00
#SBATCH -o slurm_output/slurm-%j.out

set -euo pipefail

# SLURM copies this script to /var/spool/slurmd/... — do NOT use dirname "$0".
# Run: cd project/directory && sbatch slurm/train.sh
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_ROOT"
echo "Working directory: $(pwd)"

PYTHON="${PROJECT_ROOT}/.env/bin/python3"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON=python3
fi

# Single-seed training run. Edit --config, --seed, and --output as needed.
"$PYTHON" train.py \
  --config configs/train/vits.yaml \
  --seed 42 \
  --output output/train/single_run
