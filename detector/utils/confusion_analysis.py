"""
Enhanced confusion matrix analysis for medical classification.
Includes per-class metrics, clinical error analysis, and detailed breakdown.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import logging

_logger = logging.getLogger(__name__)


def compute_per_class_metrics(y_true, y_pred, class_names=None):
    """
    Compute detailed per-class metrics from predictions.
    
    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        class_names (list): Optional class names
    
    Returns:
        pd.DataFrame: DataFrame with per-class metrics
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    n_classes = len(np.unique(y_true))
    if class_names is None:
        class_names = [f'Class {i}' for i in range(n_classes)]
    
    # Create DataFrame
    metrics_df = pd.DataFrame({
        'Class': class_names,
        'Precision': precision,
        'Recall (Sensitivity)': recall,
        'F1-Score': f1,
        'Support': support.astype(int)
    })
    
    return metrics_df


def compute_confusion_matrix_detailed(y_true, y_pred, class_names=None):
    """
    Compute detailed confusion matrix with rates and statistics.
    
    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        class_names (list): Optional class names
    
    Returns:
        tuple: (cm, metrics_dict) where metrics_dict contains FPR, FNR, etc.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    cm = confusion_matrix(y_true, y_pred)
    n_classes = cm.shape[0]
    
    if class_names is None:
        class_names = [f'Class {i}' for i in range(n_classes)]
    
    metrics = {}
    
    for i in range(n_classes):
        # True Positives, False Positives, True Negatives, False Negatives
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp  # Predicted as other class
        fp = cm[:, i].sum() - tp  # Other classes predicted as this
        tn = cm.sum() - (tp + fn + fp)
        
        # Calculate rates
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0  # Sensitivity/Recall
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0  # False Negative Rate
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        
        metrics[class_names[i]] = {
            'TP': int(tp),
            'FP': int(fp),
            'TN': int(tn),
            'FN': int(fn),
            'TPR (Sensitivity)': tpr,
            'FPR': fpr,
            'FNR': fnr,
            'TNR (Specificity)': specificity,
            'Precision': precision,
        }
    
    return cm, metrics


def plot_confusion_matrix_detailed(cm, class_names, save_path=None, normalize=False, title="Confusion Matrix"):
    """
    Plot confusion matrix with improved formatting.
    
    Args:
        cm (np.ndarray): Confusion matrix
        class_names (list): Class names
        save_path (str): Path to save figure
        normalize (bool): Whether to normalize by row (True = percentages)
        title (str): Plot title
    """
    if normalize:
        cm_plot = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2%'
    else:
        cm_plot = cm
        fmt = 'd'
    
    fig, ax = plt.subplots(figsize=(max(8, len(class_names)), max(6, len(class_names))))
    
    sns.heatmap(cm_plot, 
                annot=True, 
                fmt=fmt,
                cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': 'Count' if not normalize else 'Percentage'},
                ax=ax)
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        _logger.info(f'Confusion matrix saved to: {save_path}')
    
    plt.close()


def save_confusion_analysis_csv(y_true, y_pred, class_names, save_path):
    """
    Save detailed confusion analysis to CSV files.
    
    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        class_names (list): Class names
        save_path (str): Base path for output files (without extension)
    
    Returns:
        dict: Paths to saved files
    """
    # Compute metrics
    cm, metrics = compute_confusion_matrix_detailed(y_true, y_pred, class_names)
    per_class = compute_per_class_metrics(y_true, y_pred, class_names)
    
    # Save per-class metrics
    per_class_path = f'{save_path}_per_class_metrics.csv'
    per_class.to_csv(per_class_path, index=False)
    _logger.info(f'Per-class metrics saved to: {per_class_path}')
    
    # Save detailed rates
    metrics_df = pd.DataFrame(metrics).T
    metrics_path = f'{save_path}_detailed_metrics.csv'
    metrics_df.to_csv(metrics_path)
    _logger.info(f'Detailed metrics saved to: {metrics_path}')
    
    # Save confusion matrix
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_path = f'{save_path}_confusion_matrix.csv'
    cm_df.to_csv(cm_path)
    _logger.info(f'Confusion matrix saved to: {cm_path}')
    
    # Save normalized confusion matrix (by row)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm_df = pd.DataFrame(cm_norm, index=class_names, columns=class_names)
    cm_norm_path = f'{save_path}_confusion_matrix_normalized.csv'
    cm_norm_df.to_csv(cm_norm_path)
    _logger.info(f'Normalized confusion matrix saved to: {cm_norm_path}')
    
    return {
        'per_class_metrics': per_class_path,
        'detailed_metrics': metrics_path,
        'confusion_matrix': cm_path,
        'confusion_matrix_normalized': cm_norm_path,
    }


def generate_clinical_error_report(y_true, y_pred, class_names, output_path=None):
    """
    Generate clinical error analysis report.
    
    For multi-class classification:
    - Shows per-class metrics (Sensitivity, Specificity, Precision)
    - Identifies classes with high error rates (FN, FP)
    - Suitable for GI tract multi-class classification
    
    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        class_names (list): Class names
        output_path (str): Path to save report
    
    Returns:
        str: Report text
    """
    cm, metrics = compute_confusion_matrix_detailed(y_true, y_pred, class_names)
    
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("CLINICAL ERROR ANALYSIS REPORT")
    report_lines.append("=" * 80)
    report_lines.append(f"Total Classes: {len(class_names)}")
    report_lines.append(f"Total Samples: {np.sum(cm)}")
    report_lines.append("")
    
    # Overall accuracy
    correct = np.trace(cm)
    total = np.sum(cm)
    overall_acc = correct / total if total > 0 else 0
    report_lines.append(f"Overall Accuracy: {overall_acc:.2%}")
    report_lines.append("-" * 80)
    report_lines.append("")
    
    # Per-class analysis
    report_lines.append("PER-CLASS PERFORMANCE METRICS:")
    report_lines.append("-" * 80)
    report_lines.append("")
    
    # Sort classes by sensitivity (detection rate) - identify weak classes
    sorted_metrics = sorted(
        metrics.items(), 
        key=lambda x: x[1]['TPR (Sensitivity)']
    )
    
    for class_name, class_metrics in sorted_metrics:
        sensitivity = class_metrics['TPR (Sensitivity)']
        specificity = class_metrics['TNR (Specificity)']
        precision = class_metrics['Precision']
        fn = class_metrics['FN']
        fp = class_metrics['FP']
        
        report_lines.append(f"Class: {class_name}")
        report_lines.append(f"  Sensitivity (Recall):    {sensitivity:.2%}  - Detection rate (TP / (TP + FN))")
        report_lines.append(f"  Specificity:             {specificity:.2%}  - Correct rejection rate")
        report_lines.append(f"  Precision:               {precision:.2%}  - Accuracy when predicting this class")
        report_lines.append(f"  False Negatives:         {fn:5d}       - Missed cases (HIGH CLINICAL RISK)")
        report_lines.append(f"  False Positives:         {fp:5d}       - Over-detection (unnecessary work)")
        
        # Flag classes with problematic metrics
        issues = []
        if sensitivity < 0.80:
            issues.append(f"Low sensitivity ({sensitivity:.1%}) - missing cases")
        if fn > 5:
            issues.append(f"High FN count ({fn}) - many missed cases")
        if fp > 10:
            issues.append(f"High FP count ({fp}) - over-diagnosis")
        
        if issues:
            report_lines.append(f"  ⚠️  ISSUES: {', '.join(issues)}")
        
        report_lines.append("")
    
    # Error distribution
    report_lines.append("-" * 80)
    report_lines.append("ERROR DISTRIBUTION ANALYSIS:")
    report_lines.append("-" * 80)
    report_lines.append("")
    
    total_fn = sum(m['FN'] for m in metrics.values())
    total_fp = sum(m['FP'] for m in metrics.values())
    total_errors = total_fn + total_fp
    
    report_lines.append(f"Total False Negatives (missed cases):   {total_fn:5d}  ({total_fn/total_errors*100:.1f}% of errors)")
    report_lines.append(f"Total False Positives (over-diagnosis): {total_fp:5d}  ({total_fp/total_errors*100:.1f}% of errors)")
    report_lines.append(f"Total Classification Errors:           {total_errors:5d}  ({total_errors/total:.1f}% error rate)")
    report_lines.append("")
    
    # Worst performing classes
    report_lines.append("-" * 80)
    report_lines.append("CLASSES REQUIRING ATTENTION (Lowest Sensitivity):")
    report_lines.append("-" * 80)
    report_lines.append("")
    
    worst = sorted_metrics[:min(3, len(sorted_metrics))]
    for class_name, class_metrics in worst:
        sensitivity = class_metrics['TPR (Sensitivity)']
        fn = class_metrics['FN']
        total_class = class_metrics['TP'] + class_metrics['FN']
        report_lines.append(f"  • {class_name:30s} - Sensitivity: {sensitivity:.2%}, Missed: {fn}/{total_class}")
    
    report_lines.append("")
    report_lines.append("=" * 80)
    
    report_text = "\n".join(report_lines)
    
    if output_path:
        with open(output_path, 'w') as f:
            f.write(report_text)
        _logger.info(f'Clinical error report saved to: {output_path}')
    
    return report_text
