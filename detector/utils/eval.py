"""
Evaluation metric utilities: AUC-ROC, AUC-PR, and confusion matrix visualisation.

Functions:
  - calculate_auc_roc_scores: macro / weighted AUC-ROC (one-vs-rest)
  - calculate_auc_pr_scores:  macro / weighted AUC-PR
  - save_confusion_matrix_heatmap: annotated heatmap saved as PNG
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import average_precision_score, roc_auc_score
import logging

_logger = logging.getLogger(__name__)


def calculate_auc_roc_scores(all_targets, all_probabilities, num_classes):
    """Calculate AUC scores for classification.
    
    Args:
        all_targets (np.ndarray): Array of true labels
        all_probabilities (np.ndarray): Array of predicted probabilities (shape: [n_samples, n_classes])
        num_classes (int): Number of classes
        
    Returns:
        dict: Dictionary containing 'auc', 'auc_macro', and 'auc_weighted' scores
    """
    auc_scores = {
        'auc': 0.0,
        'auc_macro': 0.0,
        'auc_weighted': 0.0
    }
    
    try:
        # For binary classification
        if num_classes == 2:
            # AUC for class 1 (positive class)
            auc = roc_auc_score(all_targets, all_probabilities[:, 1])
            auc_scores['auc'] = auc
            auc_scores['auc_macro'] = auc
            auc_scores['auc_weighted'] = auc
        else:
            # For multi-class classification
            auc_macro = roc_auc_score(all_targets, all_probabilities, multi_class='ovr', average='macro')
            auc_weighted = roc_auc_score(all_targets, all_probabilities, multi_class='ovr', average='weighted')
            auc_scores['auc_macro'] = auc_macro
            auc_scores['auc_weighted'] = auc_weighted
            # Also calculate for binary (one-vs-rest for each class)
            try:
                auc = roc_auc_score(all_targets, all_probabilities, multi_class='ovr')
                auc_scores['auc'] = auc
            except:
                auc_scores['auc'] = auc_macro
    except Exception as e:
        _logger.warning(f'Could not calculate AUC-ROC: {e}')
    
    return auc_scores

def calculate_auc_pr_scores(all_targets, all_probabilities, num_classes):
    """Calculate AUC-PR scores for classification.
    
    Args:
        all_targets (np.ndarray): Array of true labels
        all_probabilities (np.ndarray): Array of predicted probabilities (shape: [n_samples, n_classes])
        num_classes (int): Number of classes
        
    Returns:
        dict: Dictionary containing 'auc_pr', 'auc_pr_macro', and 'auc_pr_weighted' scores
    """
    auc_pr_scores = {
        'auc': 0.0,
        'auc_macro': 0.0,
        'auc_weighted': 0.0
    }
    
    try:
        # For binary classification
        if num_classes == 2:
            # AUC-PR for class 1 (positive class)
            auc = average_precision_score(all_targets, all_probabilities[:, 1])
            auc_pr_scores['auc'] = auc
            auc_pr_scores['auc_macro'] = auc
            auc_pr_scores['auc_weighted'] = auc
        else:
            # For multi-class classification
            auc_macro = average_precision_score(all_targets, all_probabilities, average='macro')
            auc_weighted = average_precision_score(all_targets, all_probabilities, average='weighted')
            auc_pr_scores['auc_macro'] = auc_macro
            auc_pr_scores['auc_weighted'] = auc_weighted
            # Also calculate micro average
            try:
                auc = average_precision_score(all_targets, all_probabilities, average='micro')
                auc_pr_scores['auc'] = auc
            except:
                auc_pr_scores['auc'] = auc_macro
    except Exception as e:
        _logger.warning(f'Could not calculate AUC-PR: {e}')
    
    return auc_pr_scores
    

def save_confusion_matrix_heatmap(cm, class_names, save_path, title="Confusion Matrix"):
    """
    Save confusion matrix as a heatmap image.
    
    Args:
        cm: confusion matrix from sklearn
        class_names: list of class names
        save_path: path to save the image
        title: title for the plot
    """
    plt.figure(figsize=(10, 8))
    
    # Create heatmap
    sns.heatmap(cm, 
                annot=True,           # Show numbers in cells
                fmt='d',              # Integer format
                cmap='Blues',         # Color scheme
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    
    plt.title(title, fontsize=16)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()  # Close to free memory
    
    print(f"Confusion matrix heatmap saved to: {save_path}")