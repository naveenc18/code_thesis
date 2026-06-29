#!/bin/bash
#SBATCH -J FinalMC20
#SBATCH -p ls6
#SBATCH --gres=gpu:1
#SBATCH -t 48:00:00
#SBATCH -o slurm_output/slurm-%j.out

set -euo pipefail

# SLURM copies this script to /var/spool/slurmd/... — do NOT use dirname "$0".
# Run: cd project/directory && sbatch slurm/train_multi_seed.sh
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-project/directory}"
cd "$PROJECT_ROOT"
echo "Working directory: $(pwd)"
if [[ ! -f scripts/multi_seed_training.py ]]; then
  echo "ERROR: scripts/multi_seed_training.py not found. Submit with: cd $PROJECT_ROOT && sbatch slurm/train_multi_seed.sh"
  exit 1
fi

PYTHON="${PROJECT_ROOT}/.env/bin/python3"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON=python3
fi

# Multi-seed training (seeds 42–44) + held-out evaluation on test/ + explainability.
# Training still uses train/ + val/ from the YAML config; only post-training validate.py uses --eval-split.
"$PYTHON" scripts/multi_seed_training.py \
  --train-config configs/train/vits.yaml \
  --seeds 42 43 44 \
  --output-base ./results/folder \
  --gpus 1 \
  --eval-batch-size 256 \
  --eval-split test \
  --compute-gradcam \
  --gradcam-num-samples 10 \
  --eval-timeout 7200 \
  --metrics-avg macro

# Optional flags (uncomment as needed):
#   --skip-evaluation          # train only, no validate.py
#   --eval-split val           # evaluate on val/ instead of test/
#   --gradcam-num-samples 5    # fewer maps if OOM or slow runs
#   --no-clinical-report       # skip clinical error .txt (faster)
#   --distributed              # multi-GPU training (needs #SBATCH --gres=gpu:N, N>1)
#   --timeout 172800           # per-seed training timeout in seconds (default 86400)
