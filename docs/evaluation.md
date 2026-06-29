# Evaluation Guide

## Two Evaluation Modes

1. **Single-model evaluation** via `validate.py` — evaluates one checkpoint on one dataset.
2. **Two-stage evaluation** via `evaluate_two_stage_unified.py` — chains the localization model and three disease models into a cascading pipeline.

`multi_seed_training.py` calls `validate.py` automatically after each seed; you only need to call `validate.py` directly for a standalone re-evaluation.

---

## Single-Model Evaluation (`validate.py`)

### Basic Usage

```bash
python validate.py \
    --checkpoint output/train/vits_gastro5m_local/seed_044/<timestamp>/model_best.pth.tar \
    --model vit_small_patch16_224 \
    --num-classes 3 \
    --data-dir $HOME/data_thesis/flatten_data/localization_data \
    --split test \
    --class-map $HOME/data_thesis/flatten_data/localization_data/class_mapping.json \
    --metrics-avg macro \
    --results-dir ./results/standalone_eval
```

### Key Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--checkpoint` | required | Path to `.pth.tar` checkpoint |
| `--model` | required | timm model name (must match training) |
| `--num-classes` | required | Number of output classes |
| `--data-dir` | required | Dataset root directory |
| `--split` | `val` | Which split to evaluate: `train`, `val`, `test` |
| `--class-map` | — | Path to `class_mapping.json` |
| `--batch-size` | 256 | Inference batch size |
| `--metrics-avg` | `macro` | Averaging for F1: `macro`, `micro`, `weighted` |
| `--results-dir` | — | Directory to write output files |
| `--compute-calibration` | on | Compute ECE, MCE, Brier Score + calibration curve |
| `--no-compute-calibration` | — | Disable calibration computation |
| `--compute-confusion-analysis` | on | Save confusion matrix CSV files |
| `--no-compute-confusion-analysis` | — | Disable confusion analysis |
| `--compute-clinical-report` | on | Save per-class sensitivity/specificity report |
| `--no-compute-clinical-report` | — | Disable clinical report |
| `--compute-gradcam` | off | Generate explainability visualizations |
| `--gradcam-num-samples` | 10 | Number of images to visualize |
| `--compute-efficiency` | off | Compute FLOPs, parameters, latency |

### Output Files

All files are written to `--results-dir` (or current directory if not set):

```
metrics_<model>_<timestamp>.json      # All metrics in JSON
summary.csv                           # Single-row CSV for aggregation
<model>_confusion_matrix.png          # Confusion matrix heatmap
<model>_confusion_matrix_normalized.png
<model>_calibration_curve.png         # Reliability diagram
<model>_per_class_metrics.csv         # Precision/Recall/F1 per class
<model>_detailed_metrics.csv          # TP/FP/TN/FN/TPR/FPR per class
<model>_clinical_error_report.txt     # Sensitivity, specificity, error analysis
attention_rollout_visualizations/     # ViT attention maps (if --compute-gradcam)
gradcam_visualizations/               # CNN Grad-CAM maps (if --compute-gradcam)
```

### Explainability

Explainability is **automatic** — `validate.py` detects the model type and uses:
- **Vision Transformers** (ViT, Swin): Attention Rollout
- **CNNs** (ResNet, EfficientNet, ConvNeXt, DenseNet): Grad-CAM

The visualizations show the original image overlaid with the attention/activation heatmap, alongside the predicted class, true class, and confidence score.

---

## Multi-Seed Aggregation

After training all seeds, `multi_seed_training.py` aggregates results and writes:

```
results/<run>/multi_seed_aggregated_metrics.json
results/<run>/multi_seed_training_report.txt
```

The JSON structure is:
```json
{
  "auc_pr":    {"mean": 0.85, "std": 0.01, "ci_lower": 0.83, "ci_upper": 0.87},
  "auc_roc":   {"mean": 0.92, "std": 0.008, ...},
  "accuracy":  {"mean": 0.88, ...},
  ...
}
```

Confidence intervals are 95% bootstrapped CIs across the three seed results. **Use this file for thesis tables.**

To regenerate the aggregated report without retraining:
```bash
python scripts/regenerate_multi_seed_report.py --results-base ./results/<run>
```

---

## Two-Stage Cascading Evaluation (`evaluate_two_stage_unified.py`)

### How It Works

1. **Load test data** from `two_stage_test_data/test/` — folders named `<location>_<disease>` (e.g., `stomach_cancer/`, `esophagus_normal/`).
2. **Stage 1**: Run all images through the localization model to predict anatomical region (duodenum / esophagus / stomach).
3. **Stage 2**: Route each image to the predicted region's disease model and classify the finding.
4. Compute metrics independently for Stage 1 and Stage 2, plus the joint cascading accuracy.

### Running via SLURM

Update checkpoint paths in `slurm/run_two_stage_evaluation.sh`, then:

```bash
cd $HOME/egd-classification
sbatch slurm/run_two_stage_evaluation.sh
```

### Running Directly

```bash
python evaluate_two_stage_unified.py \
    --localization-checkpoint output/train/vits_gastro5m_local/seed_044/<ts>/model_best.pth.tar \
    --stomach-checkpoint     output/train/vits_stomach/seed_044/<ts>/model_best.pth.tar \
    --stomach-class-map      $HOME/data_thesis/flatten_data/two_stage_test_data/class_mapping.json \
    --esophagus-checkpoint   output/train/vits_esophagus/seed_044/<ts>/model_best.pth.tar \
    --esophagus-class-map    $HOME/data_thesis/flatten_data/two_stage_test_data/class_mapping.json \
    --duodenum-checkpoint    output/train/vits_duodenum/seed_044/<ts>/model_best.pth.tar \
    --duodenum-class-map     $HOME/data_thesis/flatten_data/two_stage_test_data/class_mapping.json \
    --data-dir               $HOME/data_thesis/flatten_data/two_stage_test_data \
    --results-dir            ./results/two_stage_eval \
    --device cuda \
    --batch-size 64
```

All three `--*-class-map` flags point to the same `two_stage_test_data/class_mapping.json`. This single file maps all 15 global disease names to indices 0–14.

### Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--batch-size` | 64 | Inference batch size (used for both stages) |
| `--device` | `cuda` | `cuda` or `cpu` |
| `--compute-explainability` | off | Generate Attention Rollout visualizations |
| `--explainability-samples` | 10 | Number of images to visualize |
| `--results-dir` | `./two_stage_results` | Output directory |

### Output Files

```
two_stage_evaluation_metrics.json       # Complete metrics for both stages
two_stage_evaluation_report.txt         # Human-readable summary
stage1_localization_confusion_matrix.png
stage1_localization_calibration.png
stage1_clinical_error_report.txt
stage2_disease_confusion_matrix.png     # All 15 classes together
stage2_disease_calibration.png
stage2_clinical_error_report.txt
explainability/                         # Attention maps (if enabled)
evaluation.log                          # Full inference log
```

### Key Metrics in `two_stage_evaluation_metrics.json`

```json
{
  "stage1_localization": {
    "accuracy": 0.97,
    "auc_roc": 0.99,
    "auc_pr": 0.98,
    "ece": 0.03,
    ...
  },
  "stage2_disease": {
    "accuracy": 0.82,
    "auc_roc": 0.91,
    "auc_pr": 0.88,
    "ece": 0.07,
    ...
  },
  "summary": {
    "cascading_accuracy": 0.79,   // fraction where BOTH stage 1 AND stage 2 are correct
    "localization_accuracy": 0.97,
    "disease_accuracy": 0.82
  }
}
```

`cascading_accuracy` is computed as the fraction of samples where both the predicted location and the predicted disease match the ground truth simultaneously. This is stricter than the product of the two individual accuracies.

---

## Preprocessing Details

Both `validate.py` and `evaluate_two_stage_unified.py` use identical preprocessing to ensure comparable results:

```
Resize(248, BICUBIC)  →  CenterCrop(224)  →  Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5))
```

The scale size of 248 comes from `floor(224 / 0.9)` where 0.9 is the `crop_pct` default for `vit_small_patch16_224` in timm. Training uses the same crop_pct but applies a random crop rather than a center crop.

> Note: the training configs set `crop_pct: 0.8` and `center_zoom: 1.28`. These control the *training-time augmentation* window. The timm `resolve_data_config` function (used by both validation scripts) reads the model's registered defaults (crop_pct=0.9) for the *validation transform*, so validation always uses 248→224 regardless of the training YAML.

---

## Interpreting Explainability Output

**Attention Rollout** (ViT models): averages attention weights across all transformer layers, propagating attention through the network. Brighter regions indicate tokens the model attends to most when making a prediction.

**Grad-CAM** (CNN models): computes gradients of the predicted class score with respect to the last convolutional feature map. Highlights discriminative spatial regions.

Both methods overlay the heatmap on the original image. Each visualization includes:
- Top row: original image
- Bottom row: heatmap overlay
- Title: `Pred: <class> (<confidence>) | True: <class>`

Saved as `sample_NNNNN.png` in the explainability directory, plus a `*_report.txt` summary listing prediction correctness per sample.
