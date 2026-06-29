# Training Guide

## Overview

Training is driven by `train.py` (a timm-based training loop). In practice you always invoke it through the `multi_seed_training.py` orchestrator, which trains N seeds sequentially and runs `validate.py` on each checkpoint automatically.

---

## Multi-Seed Training (Recommended)

```bash
python scripts/multi_seed_training.py \
    --train-config configs/train/<config>.yaml \
    --seeds 42 43 44 \
    --output-base ./results/<run_name> \
    --eval-split test \
    --eval-batch-size 256 \
    --metrics-avg macro
```

The orchestrator:
1. Calls `train.py --config <config>.yaml --seed <seed> --output output/train/<name>/seed_<NNN>` for each seed.
2. Waits for each training run to finish.
3. Calls `validate.py` on the best checkpoint for each seed.
4. Aggregates per-seed metrics and computes 95% confidence intervals.
5. Writes `multi_seed_aggregated_metrics.json` and `multi_seed_training_report.txt`.

### Key Flags

| Flag | Description |
|------|-------------|
| `--train-config` | Path to YAML config file |
| `--seeds` | Space-separated list of random seeds |
| `--output-base` | Root directory for all seed results |
| `--eval-split` | Which split to evaluate on: `train`, `val`, or `test` |
| `--eval-batch-size` | Batch size for validation (can be larger than training batch) |
| `--metrics-avg` | Averaging method for F1: `macro`, `micro`, or `weighted` |
| `--skip-evaluation` | Train only, skip validation |
| `--compute-gradcam` | Generate Grad-CAM / Attention Rollout during evaluation |
| `--gradcam-num-samples` | Number of explainability samples to generate (default 10) |
| `--distributed` | Enable multi-GPU training (requires `--gres=gpu:N` in SBATCH) |

---

## Training Each Model

All four models use `vit_small_patch16_224` with GastroNet-5M DINO pretraining. The base config is `configs/train/vits.yaml`; for each model you override `data_dir`, `num_classes`, and `output` either by editing the YAML or by passing `--opt` overrides on the command line.

### Localization Model (Stage 1)

```bash
python scripts/multi_seed_training.py \
    --train-config configs/train/vits.yaml \
    --seeds 42 43 44 \
    --output-base ./results/vits_gastro5m_local \
    --eval-split test --eval-batch-size 256 --metrics-avg macro
```

Config settings (already in `vits.yaml`):
- `data_dir: .../flatten_data/localization_data`
- `num_classes: 3`
- `output: output/train/vits_gastro5m_local`
- `repeat_class: [0, 1]` / `repeat_factor: [25, 4]` — oversamples duodenum and esophagus

### Stomach Disease Model (Stage 2)

```yaml
# In vits.yaml, set:
data_dir: '$HOME/data_thesis/flatten_data/stomach'
class_map: '$HOME/data_thesis/flatten_data/stomach/class_mapping.json'
num_classes: 6
output: 'output/train/vits_stomach'
repeat_class: [0, 1, 3, 4, 5]   # cancer, inflammation, polyp, ulcer, varices
repeat_factor: [120, 50, 50, 55, 60]
```

### Esophagus Disease Model (Stage 2)

```yaml
data_dir: '$HOME/data_thesis/flatten_data/esophagus'
class_map: '$HOME/data_thesis/flatten_data/esophagus/class_mapping.json'
num_classes: 6
output: 'output/train/vits_esophagus'
repeat_class: [0, 1, 2, 4, 5]   # barretts, cancer, inflammation, polyp, varices
repeat_factor: [7, 25, 2, 65, 8]
```

### Duodenum Disease Model (Stage 2)

```yaml
data_dir: '$HOME/data_thesis/flatten_data/duodenum'
class_map: '$HOME/data_thesis/flatten_data/duodenum/class_mapping.json'
num_classes: 3
output: 'output/train/vits_duodenum'
repeat_class: [1, 2]   # polyp, ulcer
repeat_factor: [8, 2]
```

---

## Checkpoint Location

After training, checkpoints are saved at:

```
output/train/<name>/seed_<NNN>/<YYYYMMDD-HHMMSS-model-size>/
    model_best.pth.tar      # Best checkpoint by eval_metric
    last.pth.tar            # Most recent epoch
    args.yaml               # Exact training arguments used
    summary.csv             # Per-epoch metrics log
```

The `args.yaml` file is the ground truth for what config was used for a given checkpoint — always check this file rather than the YAML template.

---

## Class Imbalance

The dataset has severe class imbalance (e.g., stomach_normal has ~2,400 test images vs. stomach_cancer has 18). Three strategies are available:

### 1. Oversampling via `repeat_class` / `repeat_factor` (default)

Minority classes are repeated in the training set. Set in the YAML config:

```yaml
repeat_class: [0, 1, 3, 4, 5]   # class indices to oversample
repeat_factor: [120, 50, 50, 55, 60]  # repetition counts
```

### 2. Weighted Cross-Entropy Loss

Set in the YAML config:

```yaml
weighted_loss: true
weight_method: 'effective_number'   # or 'inverse_frequency' / 'logarithmic'
smoothing: 0.0                      # must set to 0 to activate weighted loss
```

When `smoothing > 0` (default 0.1), the loss selection in `train.py` prefers weighted loss over label smoothing. If you want label smoothing AND weighted loss, set `smoothing: 0.0` — the weighted loss is applied directly as a weight tensor in `nn.CrossEntropyLoss`.

### 3. Focal Loss

```yaml
use_focal_loss: true
focal_gamma: 2.0
focal_beta: 0.9999
weight_method: 'effective_number'
smoothing: 0.0    # must set to 0 to activate focal loss
```

**Loss selection priority in `train.py`**: focal loss → weighted loss → label smoothing → plain cross-entropy. Both focal and weighted loss require `smoothing: 0.0` (or omitting `smoothing`) to activate.

---

## Training Hyperparameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| Optimizer | AdamW | timm default |
| Learning rate | 0.001 | |
| LR schedule | Cosine | |
| Warmup epochs | 10 | |
| Epochs | 100 | |
| Batch size | 64 | |
| Gradient clipping | 1.0 | |
| Label smoothing | 0.1 | Default unless overridden |
| Vertical flip | 0.5 | Data augmentation |
| `crop_pct` | 0.8 during training | Affects augmentation crop |
| `center_zoom` | 1.28 | Endoscopy-specific: zooms in to remove black borders |
| Input resolution | 224×224 | |
| Eval metric | `auc_pr_macro` | Used for `model_best.pth.tar` selection |

---

## Alternative Architectures

| Config file | Model | Pretraining |
|-------------|-------|-------------|
| `vits.yaml` | `vit_small_patch16_224` | GastroNet-5M DINO |
| `resnet50.yaml` | `resnet50` | GastroNet-5M DINO |
| `efficientnet_b0.yaml` | `efficientnet_b0` | ImageNet |
| `convnext_tiny.yaml` | `convnext_tiny` | ImageNet |
| `densenet.yaml` | `densenet121` | ImageNet |
| `swin.yaml` | `swin_base_patch4_window7_224_ms_in22k_ft_in1k` | IN-22k fine-tuned |
| `vit_base_224.yaml` | `vit_base_patch16_224` | ImageNet |

Only `vits.yaml` and `resnet50.yaml` are included in the repository. Create additional configs by copying one and adjusting `model`, `pretrained`, and `pretrained_path`.

All architectures use the same `multi_seed_training.py` workflow; only the `--train-config` argument changes.

---

## SLURM Notes

The training scripts are designed for the `ls6` SLURM partition. Submit from the project root:

```bash
cd $HOME/code
sbatch slurm/train_multi_seed.sh
```

Do not use `cd` inside a script path or `dirname "$0"` — SLURM copies the script before execution so relative paths break. All scripts use `SLURM_SUBMIT_DIR` to find the project root.

Monitor progress:
```bash
tail -f slurm_output/slurm-<JOBID>.out
squeue -u $USER
```
