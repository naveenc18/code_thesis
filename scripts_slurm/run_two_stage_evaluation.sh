#!/bin/bash
#SBATCH -J TwoStageEval
#SBATCH -p ls6
#SBATCH --gres=gpu:1
#SBATCH -t 04:00:00
#SBATCH -o slurm_output/slurm-two-stage-%j.out

set -euo pipefail

# SLURM copies this script to /var/spool/slurmd/... — do NOT use dirname "$0".
# Run: cd project/directory && sbatch slurm/run_two_stage_evaluation.sh
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-/project/directory}"
cd "$PROJECT_ROOT"
echo "Working directory: $(pwd)"

if [[ ! -f evaluate_two_stage_unified.py ]]; then
  echo "ERROR: evaluate_two_stage_unified.py not found. Submit with: cd $PROJECT_ROOT && sbatch slurm/run_two_stage_evaluation.sh"
  exit 1
fi

PYTHON="${PROJECT_ROOT}/.env/bin/python3"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON=python3
fi

# Colors for output (only work in interactive mode, but harmless in logs)
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# Configuration
DATA_DIR=""
RESULTS_DIR="${PROJECT_ROOT}/results/two_stage_evaluation_$(date +%Y%m%d_%H%M%S)"

# Models (update with correct paths)
LOCALIZATION_MODEL="${PROJECT_ROOT}/output/train/"
STOMACH_MODEL="${PROJECT_ROOT}/output/train/"
ESOPHAGUS_MODEL="${PROJECT_ROOT}/output/train/"
DUODENUM_MODEL="${PROJECT_ROOT}/output/train/"

# Class maps (unified file for all locations)
CLASS_MAP="${DATA_DIR}/class_mapping.json"
STOMACH_CLASS_MAP="$CLASS_MAP"
ESOPHAGUS_CLASS_MAP="$CLASS_MAP"
DUODENUM_CLASS_MAP="$CLASS_MAP"

# Print header
echo ""
echo "╔════════════════════════════════════════════════════════════════════════════╗"
echo "║              TWO-STAGE ENDOSCOPY MODEL EVALUATION PIPELINE                 ║"
echo "║                         (SLURM-Compatible)                                 ║"
echo "╚════════════════════════════════════════════════════════════════════════════╝"
echo ""

# Verify models exist
echo "[1/4] Verifying model checkpoints..."

models=(
    "Localization" "$LOCALIZATION_MODEL"
    "Stomach" "$STOMACH_MODEL"
    "Esophagus" "$ESOPHAGUS_MODEL"
    "Duodenum" "$DUODENUM_MODEL"
)

for ((i=0; i<${#models[@]}; i+=2)); do
    name="${models[i]}"
    path="${models[i+1]}"
    if [ -f "$path" ]; then
        echo "  ✓ $name: $path"
    else
        echo "  ✗ $name: File not found - $path"
        exit 1
    fi
done

# Verify class maps exist
echo ""
echo "[2/4] Verifying class mappings..."
class_maps=(
    "Stomach" "$STOMACH_CLASS_MAP"
    "Esophagus" "$ESOPHAGUS_CLASS_MAP"
    "Duodenum" "$DUODENUM_CLASS_MAP"
)

for ((i=0; i<${#class_maps[@]}; i+=2)); do
    name="${class_maps[i]}"
    path="${class_maps[i+1]}"
    if [ -f "$path" ]; then
        echo "  ✓ $name: $path"
    else
        echo "  ✗ $name: File not found - $path"
        exit 1
    fi
done

# Create results directory
echo ""
echo "[3/4] Creating output directory..."
mkdir -p "$RESULTS_DIR"
mkdir -p slurm_output
echo "  ✓ Results will be saved to: $RESULTS_DIR"

# Run evaluation
echo ""
echo "[4/4] Starting two-stage evaluation..."
echo ""
echo "═════════════════════════════════════════════════════════════════════════════"
echo ""

"$PYTHON" evaluate_two_stage_unified.py \
    --localization-checkpoint "$LOCALIZATION_MODEL" \
    --stomach-checkpoint "$STOMACH_MODEL" \
    --stomach-class-map "$STOMACH_CLASS_MAP" \
    --esophagus-checkpoint "$ESOPHAGUS_MODEL" \
    --esophagus-class-map "$ESOPHAGUS_CLASS_MAP" \
    --duodenum-checkpoint "$DUODENUM_MODEL" \
    --duodenum-class-map "$DUODENUM_CLASS_MAP" \
    --data-dir "$DATA_DIR" \
    --results-dir "$RESULTS_DIR" \
    --device cuda \
    --compute-explainability \
    --explainability-samples 15

EVAL_EXIT=$?

echo ""
echo "═════════════════════════════════════════════════════════════════════════════"
echo ""

# Print completion message
if [ $EVAL_EXIT -eq 0 ]; then
    echo "✓ EVALUATION COMPLETED SUCCESSFULLY"
    echo ""
    echo "Results Location:"
    echo "  $RESULTS_DIR"
    echo ""
    echo "Output Files:"
    echo "  • two_stage_evaluation_metrics.json           - Complete metrics in JSON"
    echo "  • two_stage_evaluation_report.txt             - Summary report"
    echo "  • stage1_localization_confusion_matrix.png    - Stage 1 confusion matrix"
    echo "  • stage1_localization_calibration.png         - Stage 1 calibration curve"
    echo "  • stage2_*_confusion_matrix.png               - Stage 2 confusion matrices"
    echo "  • stage2_*_calibration.png                    - Stage 2 calibration curves"
    echo "  • stage2_*_explainability/                    - Attention rollout visualizations"
    echo "  • stage2_*_attention_rollout_report.txt       - Explainability reports"
    echo ""
    echo "Quick View:"
    echo "  JSON Results: cat $RESULTS_DIR/two_stage_evaluation_metrics.json"
    echo "  Text Report: cat $RESULTS_DIR/two_stage_evaluation_report.txt"
    echo ""
else
    echo "✗ EVALUATION FAILED (Exit code: $EVAL_EXIT)"
    echo "Check logs in: $RESULTS_DIR"
    exit $EVAL_EXIT
fi

exit 0
