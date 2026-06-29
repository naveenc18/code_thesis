#!/bin/bash
#SBATCH -J Validate
#SBATCH -p ls6
#SBATCH --gres=gpu:1
#SBATCH -t 02:00:00
#SBATCH -o slurm_output/slurm-val-%j.out

set -euo pipefail

# SLURM copies this script to /var/spool/slurmd/... — do NOT use dirname "$0".
# Run: cd project/directory && sbatch slurm/val.sh
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_ROOT"
echo "Working directory: $(pwd)"

PYTHON="${PROJECT_ROOT}/.env/bin/python3"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON=python3
fi

# Single-checkpoint evaluation. Set CHECKPOINT, DATA_DIR, CLASS_MAP, NUM_CLASSES before running.
CHECKPOINT="output/train/<run>/seed_042/<timestamp>/model_best.pth.tar"
DATA_DIR="$HOME/data_thesis/flatten_data/localization_data"
CLASS_MAP="$HOME/data_thesis/flatten_data/localization_data/class_mapping.json"
NUM_CLASSES=3

"$PYTHON" validate.py \
  --checkpoint "$CHECKPOINT" \
  --model vit_small_patch16_224 \
  --num-classes "$NUM_CLASSES" \
  --data-dir "$DATA_DIR" \
  --class-map "$CLASS_MAP" \
  --split test \
  --metrics-avg macro \
  --results-dir ./results/standalone_eval
