# detector — Internal Utility Library

This package provides supporting modules for the EGD classification pipeline.
It is imported by `train.py`, `validate.py`, and `evaluate_two_stage_unified.py`.

---

## Sub-packages

### `detector/training/`

Dataset loading and class-imbalance handling.

| Module | Purpose |
|--------|---------|
| `dataset_factory.py` | `create_dataset()` — resolves train/val split paths; wraps with `ClassRepeatDataset` when oversampling is configured |
| `class_repeat_dataset.py` | `ClassRepeatDataset` — repeats minority-class samples to reduce imbalance during training |
| `center_zoom.py` | `CenterZoom` augmentation — crops the central circular region of endoscopy frames, removing black borders |

### `detector/utils/`

Evaluation, calibration, explainability, and loss functions.

| Module | Purpose |
|--------|---------|
| `eval.py` | AUC-ROC and AUC-PR computation (macro / weighted); confusion matrix heatmap |
| `calibration.py` | ECE, MCE, Brier Score; reliability diagram plot |
| `confusion_analysis.py` | Per-class precision / recall / F1 CSV; clinical error report (missed diseases, false positives) |
| `explainability_gradcam.py` | Grad-CAM saliency maps for CNN backbones; Attention Rollout for ViT backbones |
| `focal_loss.py` | `FocalLoss` — focal loss with optional class weighting for severe imbalance |
| `class_weights.py` | Effective-number and inverse-frequency class weight computation for weighted CE loss |
| `efficiency_metrics.py` | Model profiling: FLOPs, parameter count, inference latency, memory footprint, throughput |
