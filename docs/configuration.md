# Configuration Reference

Training is controlled by YAML files in `configs/train/`. These are passed to `train.py` via `--config`. All standard timm arguments are also accepted as command-line overrides.

---

## Config Files

| File | Purpose |
|------|---------|
| `vits.yaml` | ViT-Small/16 + GastroNet-5M — primary model (localization and disease) |
| `resnet50.yaml` | ResNet-50 + GastroNet-5M |
| `efficientnet_b0.yaml` | EfficientNet-B0 + ImageNet pretraining |
| `convnext_tiny.yaml` | ConvNeXt-Tiny + ImageNet pretraining |
| `densenet.yaml` | DenseNet-121 + ImageNet pretraining |
| `swin.yaml` | Swin-Base, IN-22k pretrained |
| `vit_base_224.yaml` | ViT-Base/16 + ImageNet pretraining |
| `vits_weighted_loss.yaml` | ViT-Small + GastroNet-5M + weighted CE loss |
| `vits_focal.yaml` | ViT-Small + GastroNet-5M + focal loss |

> Only `vits.yaml` and `resnet50.yaml` are included in the repository. The table above shows the full naming convention — create additional configs by copying one of these two files and adjusting the `model`, `pretrained`, and `pretrained_path` fields.

---

## Field Reference

### Data

| Field | Type | Description |
|-------|------|-------------|
| `data_dir` | string | Root dataset directory; must contain `train/`, `val/`, `test/` subdirectories |
| `class_map` | string | Path to `class_mapping.json` — maps class name to integer index |
| `num_classes` | int | Number of output classes |
| `train_split` | string | Subdirectory name for training data (default: `train`) |
| `val_split` | string | Subdirectory name for validation data (default: `val`) |
| `workers` | int | DataLoader worker threads |

### Model

| Field | Type | Description |
|-------|------|-------------|
| `model` | string | timm model identifier (e.g., `vit_small_patch16_224`) |
| `pretrained` | bool | Use timm's default pretraining (ImageNet) if `pretrained_path` is not set |
| `pretrained_path` | string | Path to custom `.pth` weights file (GastroNet-5M) |
| `num_classes` | int | Must match the number of classes in `data_dir` |

### Training Schedule

| Field | Type | Description |
|-------|------|-------------|
| `epochs` | int | Total training epochs |
| `batch_size` | int | Per-GPU training batch size |
| `lr` | float | Peak learning rate |
| `sched` | string | LR schedule: `cosine`, `step`, `plateau` |
| `warmup_epochs` | int | Linear warmup epochs before main schedule |
| `clip_grad` | float | Gradient clipping max norm |
| `weight_decay` | float | L2 regularization (default: timm value) |
| `eval_metric` | string | Metric used to select `model_best.pth.tar`: `auc_pr_macro`, `auc_roc`, `top1`, etc. |
| `log_interval` | int | Steps between training log lines |
| `output` | string | Directory to save checkpoints |

### Preprocessing and Augmentation

| Field | Type | Description |
|-------|------|-------------|
| `crop_pct` | float | Training augmentation crop fraction |
| `center_zoom` | float | Zoom factor applied before random crop — use 1.28 to remove endoscope black border |
| `scale` | list[float] | Min/max scale for random resized crop, e.g., `[1.0, 1.0]` disables rescaling |
| `vflip` | float | Probability of vertical flip augmentation |
| `aa` | string | AutoAugment policy (e.g., `v0`) — disabled by default |
| `color_jitter` | float | Color jitter strength — disabled by default |
| `reprob` | float | Random erasing probability — disabled by default |

> During **validation**, the preprocessing is always Resize(248) + CenterCrop(224) + Normalize, derived from the model's timm defaults regardless of the crop_pct set in the training YAML.

### Class Imbalance

| Field | Type | Description |
|-------|------|-------------|
| `repeat_class` | list[int] | Class indices to oversample |
| `repeat_factor` | list[int] | Number of times each listed class is repeated per epoch |
| `weighted_loss` | bool | Enable weighted cross-entropy loss |
| `use_focal_loss` | bool | Enable focal loss |
| `weight_method` | string | Class weight computation: `inverse_frequency`, `effective_number`, `logarithmic` |
| `focal_gamma` | float | Focal loss focusing parameter (default: 2.0) |
| `focal_beta` | float | Effective number beta parameter (default: 0.9999) |

**Loss selection priority** (highest wins):
1. `use_focal_loss: true`
2. `weighted_loss: true`
3. `smoothing > 0` → Label Smoothing Cross-Entropy
4. Default → standard Cross-Entropy

To activate weighted or focal loss, you must set `smoothing: 0.0` (or omit the field).

### Loss Configuration

| Field | Type | Description |
|-------|------|-------------|
| `smoothing` | float | Label smoothing coefficient (default: 0.1); set to 0.0 to use weighted/focal loss |
| `bce_loss` | bool | Use Binary Cross-Entropy (for multi-label tasks) |

---

## Example: Localization Config

```yaml
# configs/train/vits.yaml (simplified)
model: vit_small_patch16_224
pretrained: true
pretrained_path: '$HOME/models/custom_weights/VITS_GastroNet-5M_DINOv1.pth'

data_dir: '$HOME/data_thesis/flatten_data/localization_data'
class_map: '$HOME/data_thesis/flatten_data/localization_data/class_mapping.json'
num_classes: 3
output: 'output/train/vits_gastro5m_local'

epochs: 100
batch_size: 64
lr: 0.001
sched: cosine
warmup_epochs: 10
eval_metric: auc_pr_macro

# Oversample duodenum (index 0) and esophagus (index 1) to balance with stomach
repeat_class: [0, 1]
repeat_factor: [25, 4]

crop_pct: 0.8
center_zoom: 1.28
scale: [1.0, 1.0]
vflip: 0.5
clip_grad: 1.0
workers: 4
smoothing: 0.1
```

---

## Overriding Config Values from Command Line

Any YAML field can be overridden without editing the file using `--opt key value`:

```bash
python train.py --config configs/train/vits.yaml \
    --opt data_dir /path/to/other_data \
    --opt num_classes 6 \
    --opt output output/train/custom_run
```

The `multi_seed_training.py` orchestrator uses this mechanism to inject `--seed` and `--output` per seed.
