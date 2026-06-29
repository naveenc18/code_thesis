"""
Calibration metrics for evaluating model confidence.
Includes ECE (Expected Calibration Error), MCE (Maximum Calibration Error), and Brier Score.
"""

import numpy as np
import matplotlib.pyplot as plt
import logging

_logger = logging.getLogger(__name__)


def calculate_expected_calibration_error(y_true, y_prob, n_bins=10):
    """
    Calculate Expected Calibration Error (ECE).
    
    ECE measures the difference between predicted probabilities and actual accuracy.
    Lower ECE indicates better calibration.
    
    Supports multi-class: computes ECE based on predicted class probabilities.
    
    Args:
        y_true (np.ndarray): True class labels (shape: [n_samples])
        y_prob (np.ndarray): Predicted probabilities (shape: [n_samples] for binary or [n_samples, n_classes])
        n_bins (int): Number of bins for calibration (default: 10)
    
    Returns:
        float: Expected Calibration Error (0-1, lower is better)
    """
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    
    # Get predicted class and max probability
    if y_prob.ndim == 2:
        # Multi-class: use max probability across classes
        confidence = np.max(y_prob, axis=1)
        predictions = np.argmax(y_prob, axis=1)
    else:
        # Binary: use probability for positive class
        confidence = y_prob
        predictions = (y_prob >= 0.5).astype(int)
    
    # Create bins based on confidence
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(confidence, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)
    
    n_samples = y_true.shape[0]
    ece = 0.0
    
    for bin_idx in range(n_bins):
        mask = bin_indices == bin_idx
        if mask.sum() == 0:
            continue
        
        # Accuracy within bin: % of correct predictions
        bin_accuracy = (y_true[mask] == predictions[mask]).astype(float).mean()
        # Confidence within bin: average predicted probability
        bin_confidence = confidence[mask].mean()
        bin_weight = mask.sum() / n_samples
        
        ece += bin_weight * np.abs(bin_accuracy - bin_confidence)
    
    return ece


def calculate_maximum_calibration_error(y_true, y_prob, n_bins=10):
    """
    Calculate Maximum Calibration Error (MCE).
    
    MCE is the maximum absolute difference between predicted probabilities and actual accuracy.
    Supports multi-class classification.
    
    Args:
        y_true (np.ndarray): True class labels
        y_prob (np.ndarray): Predicted probabilities
        n_bins (int): Number of bins for calibration
    
    Returns:
        float: Maximum Calibration Error (0-1, lower is better)
    """
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    
    # Get predicted class and max probability
    if y_prob.ndim == 2:
        confidence = np.max(y_prob, axis=1)
        predictions = np.argmax(y_prob, axis=1)
    else:
        confidence = y_prob
        predictions = (y_prob >= 0.5).astype(int)
    
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(confidence, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)
    
    mce = 0.0
    for bin_idx in range(n_bins):
        mask = bin_indices == bin_idx
        if mask.sum() == 0:
            continue
        
        bin_accuracy = (y_true[mask] == predictions[mask]).astype(float).mean()
        bin_confidence = confidence[mask].mean()
        
        mce = max(mce, np.abs(bin_accuracy - bin_confidence))
    
    return mce


def calculate_brier_score(y_true, y_prob):
    """
    Calculate Brier Score (Mean Squared Error between predicted probabilities and true labels).
    
    Brier Score = (1/N) * Σ(prob - true)²
    Lower is better (0 = perfect calibration, 1 = worst).
    
    Args:
        y_true (np.ndarray): True class labels (0/1 for binary, or class indices)
        y_prob (np.ndarray): Predicted probabilities
    
    Returns:
        float: Brier Score (0-1, lower is better)
    """
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    
    if y_prob.ndim == 2:
        # Multi-class Brier score (Murphy 1973): one-hot encoding over all classes
        n_classes = y_prob.shape[1]
        y_true_onehot = np.zeros((len(y_true), n_classes))
        y_true_onehot[np.arange(len(y_true)), y_true.astype(int)] = 1
        brier = np.mean(np.sum((y_prob - y_true_onehot) ** 2, axis=1))
    else:
        y_true_binary = (y_true == 1).astype(float)
        brier = np.mean((y_prob - y_true_binary) ** 2)
    return brier


def plot_calibration_curve(y_true, y_prob, save_path=None, n_bins=10, title="Calibration Curve"):
    """
    Plot calibration curve showing predicted probability vs observed frequency.
    
    Args:
        y_true (np.ndarray): True class labels
        y_prob (np.ndarray): Predicted probabilities
        save_path (str): Path to save the plot
        n_bins (int): Number of bins
        title (str): Plot title
    
    Returns:
        dict: Dictionary with bin data for plotting
    """
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    if y_prob.ndim == 2:
        confidence = np.max(y_prob, axis=1)
        predictions = np.argmax(y_prob, axis=1)
    else:
        confidence = y_prob
        predictions = (y_prob >= 0.5).astype(int)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(confidence, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_accuracy = np.zeros(n_bins)
    bin_confidence = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins)

    for bin_idx in range(n_bins):
        mask = bin_indices == bin_idx
        if mask.sum() > 0:
            bin_accuracy[bin_idx] = (y_true[mask] == predictions[mask]).astype(float).mean()
            bin_confidence[bin_idx] = confidence[mask].mean()
            bin_counts[bin_idx] = mask.sum()
    
    # Create plot
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Plot calibration curve
    ax.plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated', linewidth=2)
    ax.scatter(bin_confidence, bin_accuracy, s=bin_counts, alpha=0.7, label='Model', linewidth=2)
    
    # Add labels and formatting
    ax.set_xlabel('Mean Predicted Probability', fontsize=12)
    ax.set_ylabel('Observed Frequency (Accuracy)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        _logger.info(f'Calibration curve saved to: {save_path}')
    
    plt.close()
    
    return {
        'bin_centers': bin_centers,
        'bin_confidence': bin_confidence,
        'bin_accuracy': bin_accuracy,
        'bin_counts': bin_counts
    }


def get_calibration_metrics(y_true, y_prob, n_bins=10):
    """
    Compute all calibration metrics.
    
    Args:
        y_true (np.ndarray): True labels
        y_prob (np.ndarray): Predicted probabilities
        n_bins (int): Number of bins for ECE/MCE
    
    Returns:
        dict: Dictionary containing ECE, MCE, and Brier Score
    """
    ece = calculate_expected_calibration_error(y_true, y_prob, n_bins)
    mce = calculate_maximum_calibration_error(y_true, y_prob, n_bins)
    brier = calculate_brier_score(y_true, y_prob)
    
    return {
        'ece': ece,
        'mce': mce,
        'brier_score': brier
    }
