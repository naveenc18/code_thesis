# Deep Learning for Esophago-Gastro-Duodenoscopy (EGD) Classification

This repository contains the training and evaluation pipeline for a thesis comparing deep learning architectures on endoscopy image classification. The pipeline supports two evaluation paradigms:

- **Single-model evaluation**: one model classifies all disease classes directly.
- **Two-stage cascading evaluation**: a localization model first predicts the anatomical region (stomach / esophagus / duodenum), then a region-specific disease model classifies findings.

All reported results use multi-seed training (seeds 42, 43, 44) with 95% confidence intervals.

---

## Repository Structure

```
egd-classification/
├── train.py                        # Core training script (timm-based)
├── validate.py                     # Evaluation: metrics, calibration, explainability
├── evaluate_two_stage_unified.py   # Two-stage cascading evaluation
├── slurm/
│   ├── train_multi_seed.sh         # SLURM: 3-seed train + evaluate (main workflow)
│   ├── run_two_stage_evaluation.sh # SLURM: two-stage evaluation for one seed
│   ├── train.sh                    # SLURM: single-seed training (dev/debug)
│   └── val.sh                      # SLURM: single-checkpoint evaluation (standalone)
├── configs/train/                  # YAML training configurations (vits.yaml, resnet50.yaml)
├── scripts/
│   ├── multi_seed_training.py          # Orchestrator: trains N seeds, aggregates CI
│   └── aggregate_two_stage_ci.py       # Aggregates two-stage CI across seeds
├── detector/utils/
│   ├── eval.py                     # AUC-ROC, AUC-PR computation
│   ├── calibration.py              # ECE, MCE, calibration curve
│   ├── confusion_analysis.py       # Confusion matrix, clinical error report
│   ├── explainability_gradcam.py   # Grad-CAM (CNN) and Attention Rollout (ViT)
│   ├── focal_loss.py               # Focal loss implementation
│   └── class_weights.py            # Weighted cross-entropy loss
├── docs/
│   ├── training.md                 # Training guide
│   ├── evaluation.md               # Evaluation guide
│   └── configuration.md            # Config YAML reference
├── output/train/                   # Trained checkpoints (generated)
├── results/                        # Evaluation results (generated)
└── requirements.txt
```

---

## Setup

### 1. Python Environment

```bash
cd egd-classification
python3 -m venv .env
source .env/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

The virtual environment is expected at `.env/` relative to the project root. All SLURM scripts use `.env/bin/python3` automatically.

### 2. Pretrained Weights

The models use domain-specific GastroNet-5M DINO pretraining. Place weights at:

```
$HOME/models/custom_weights/
    VITS_GastroNet-5M_DINOv1.pth    # ViT-Small/16 pretrained on GastroNet-5M
    RN50_GastroNet-5M_DINOv1.pth    # ResNet-50 pretrained on GastroNet-5M
```

Paths are referenced directly in the YAML configs under `pretrained_path`.

### 3. Dataset Structure

Data is organized as flat class-folder datasets under:

```
$HOME/data_thesis/flatten_data/
├── localization_data/          # Stage 1: anatomical localization (3 classes)
│   ├── class_mapping.json      # {"duodenum": 0, "esophagus": 1, "stomach": 2}
│   ├── train/  (10,285 images)
│   ├── val/    (2,570 images)
│   └── test/   (3,215 images)
├── disease_only/               # Disease-only generalist model (16 classes)
│   ├── class_mapping.json      # 16 classes: duodenum_*, esophagus_*, stomach_*
│   ├── train/  (10,472 images)
│   ├── val/    (2,616 images)
│   └── test/   (3,273 images)
├── stomach/                    # Stage 2: stomach disease (6 classes)
│   ├── class_mapping.json
│   ├── train/  (8,245 images)
│   ├── val/    (2,057 images)
│   └── test/   (2,577 images)
├── esophagus/                  # Stage 2: esophagus disease (6 classes)
│   ├── class_mapping.json
│   ├── train/  (1,789 images)
│   ├── val/    (449 images)
│   └── test/   (560 images)
├── duodenum/                   # Stage 2: duodenum disease (3 classes)
│   ├── class_mapping.json
│   ├── train/  (251 images)
│   ├── val/    (64 images)
│   └── test/   (78 images)
└── two_stage_test_data/        # Unified test set for two-stage evaluation
    ├── class_mapping.json      # 15 global disease classes
    └── test/
        ├── duodenum_normal/
        ├── duodenum_polyp/
        ├── ...                 # folders named: <location>_<disease>
        └── stomach_varices/
```

Each split folder contains one subdirectory per class with `.jpg`/`.png` images.

---

## Reproducing Results

### Step 1 — Train Localization Model (Stage 1)

Edit `configs/train/vits.yaml` to point `data_dir` at `flatten_data/localization_data` and `num_classes: 3`, then:

```bash
cd egd-classification
# Edit train_multi_seed.sh: set --output-base ./results/vits_localization
sbatch slurm/train_multi_seed.sh
```

Trains seeds 42, 43, 44 and evaluates each on the test set. Aggregated results with 95% CI are written to `results/vits_localization/multi_seed_aggregated_metrics.json`.

### Step 2 — Train Disease-Only Generalist Model

Edit the YAML: `data_dir: flatten_data/disease_only`, `num_classes: 16`, then:

```bash
# Edit train_multi_seed.sh: set --output-base ./results/vits_disease_only
sbatch slurm/train_multi_seed.sh
```

### Step 3 — Train Stage 2 Specialists

Repeat for each location (update `data_dir`, `num_classes`, and `--output-base` each time):

| Location  | `data_dir`              | `num_classes` | `--output-base`             |
|-----------|-------------------------|---------------|-----------------------------|
| Stomach   | `flatten_data/stomach`  | 6             | `results/vits_stomach`      |
| Esophagus | `flatten_data/esophagus`| 6             | `results/vits_esophagus`    |
| Duodenum  | `flatten_data/duodenum` | 3             | `results/vits_duodenum`     |

See [docs/training.md](docs/training.md) for full per-location details.

### Step 4 — Run Two-Stage Evaluation (per seed)

Run `run_two_stage_evaluation.sh` once per seed, each time pointing to that seed's localization and specialist checkpoints. Save results to separate seed folders:

```bash
# Repeat for seeds 042, 043, 044 — update checkpoint paths and RESULTS_DIR each time
# e.g. RESULTS_DIR=results/two_stage/seed_042
sbatch slurm/run_two_stage_evaluation.sh
```

### Step 5 — Aggregate Two-Stage CI

```bash
python scripts/aggregate_two_stage_ci.py \
    --results-dir results/two_stage \
    --seeds 42 43 44
```

Reads `results/two_stage/seed_042/`, `seed_043/`, `seed_044/` and writes `two_stage_aggregated_metrics.json` with mean ± 95% CI.

### Step 6 — Compare Architectures

To train alternative architectures (ResNet-50, EfficientNet-B0, etc.) use the corresponding configs in `configs/train/` and repeat Steps 1–3 with the different config file.

---

## Key Output Files

### Multi-Seed Training

| File | Contents |
|------|----------|
| `results/<run>/multi_seed_aggregated_metrics.json` | Mean ± 95% CI for all metrics across seeds |
| `results/<run>/multi_seed_training_report.txt` | Human-readable summary |
| `results/<run>/seed_0NN_eval/metrics_*.json` | Per-seed metric JSON |
| `results/<run>/seed_0NN_eval/*_confusion_matrix.png` | Confusion matrix heatmap |
| `results/<run>/seed_0NN_eval/*_calibration_curve.png` | Reliability diagram |
| `results/<run>/seed_0NN_eval/*_clinical_error_report.txt` | Per-class sensitivity/specificity |
| `results/<run>/seed_0NN_eval/attention_rollout_visualizations/` | Explainability maps |

### Two-Stage Evaluation

| File | Contents |
|------|----------|
| `two_stage_evaluation_metrics.json` | Stage 1 + Stage 2 metrics, cascading accuracy |
| `two_stage_evaluation_report.txt` | Human-readable summary |
| `stage1_localization_confusion_matrix.png` | Stage 1 confusion matrix |
| `stage1_localization_calibration.png` | Stage 1 calibration curve |
| `stage1_clinical_error_report.txt` | Stage 1 per-class sensitivity/specificity |
| `stage2_disease_confusion_matrix.png` | Stage 2 global disease confusion matrix |
| `stage2_disease_calibration.png` | Stage 2 calibration curve |
| `stage2_clinical_error_report.txt` | Stage 2 per-class sensitivity/specificity |
| `explainability/` | Attention rollout visualizations (if `--compute-explainability`) |

---

## Metrics

All metrics are reported on the **0–1 scale** (not percent).

| Metric | Description |
|--------|-------------|
| `auc_pr` | Area under Precision-Recall curve, macro-averaged across classes |
| `auc_roc` | Area under ROC curve, macro-averaged across classes |
| `accuracy` | Top-1 accuracy |
| `macro_f1_score` | F1-score, macro-averaged |
| `ece` | Expected Calibration Error (lower is better) |
| `mce` | Maximum Calibration Error |

The primary thesis metric is **AUC-PR (macro)** — chosen because it is more informative than AUC-ROC under class imbalance.

---

## Further Documentation

- [docs/training.md](docs/training.md) — Config parameters, per-location training commands, class imbalance options
- [docs/evaluation.md](docs/evaluation.md) — `validate.py` flags, two-stage evaluation options, explainability
- [docs/configuration.md](docs/configuration.md) — Complete YAML config field reference
