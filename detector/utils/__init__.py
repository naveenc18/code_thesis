"""
detector.utils — evaluation, calibration, and explainability utilities.

Modules:
  eval                  — AUC-ROC, AUC-PR, confusion matrix heatmap
  calibration           — ECE, MCE, Brier Score, reliability diagram
  confusion_analysis    — per-class metrics, clinical error report
  explainability_gradcam — Grad-CAM (CNN) and Attention Rollout (ViT)
  focal_loss            — FocalLoss for class-imbalance training
  class_weights         — effective-number and inverse-frequency class weights
  efficiency_metrics    — FLOPs, parameter count, latency, throughput profiling
"""
