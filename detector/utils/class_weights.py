"""
Utility module for calculating class weights from imbalanced datasets.
Used to handle class imbalance in cross-entropy loss.
"""

import torch
import numpy as np
from collections import Counter
from pathlib import Path


def calculate_class_weights(dataset, num_classes=None, method='inverse_frequency', beta=0.9999, device='cuda'):
    """
    Calculate class weights from dataset to handle class imbalance.
    
    Args:
        dataset: PyTorch dataset object with samples and targets
        num_classes: Number of classes. If None, inferred from dataset
        method: Type of weighting method:
            - 'inverse_frequency': weight = 1 / frequency (most common)
            - 'effective_number': weight = (1 - beta) / (1 - beta^n_i)
            - 'logarithmic': weight = 1 / log(1 + frequency)
        beta: Beta parameter for effective_number method (0.99-0.9999, default: 0.9999)
        device: Device to place weights tensor ('cuda' or 'cpu')
    
    Returns:
        torch.Tensor: Class weights of shape (num_classes,)
    """
    print(f"Calculating class weights using '{method}' method...")
    
    # Collect all labels from dataset
    labels = []
    if hasattr(dataset, 'targets'):
        # Some datasets have direct targets attribute
        labels = dataset.targets
    elif hasattr(dataset, 'samples'):
        # timm ImageDataset has samples (path, label) tuples
        labels = [s[1] for s in dataset.samples]
    elif hasattr(dataset, 'parser') and hasattr(dataset.parser, 'samples'):
        # Alternative path for some datasets
        labels = [s[1] for s in dataset.parser.samples]
    else:
        # Fallback: iterate through dataset
        for i in range(len(dataset)):
            try:
                _, label = dataset[i]
                labels.append(label)
            except:
                # Handle case where dataset doesn't return (image, label)
                pass
    
    labels = np.array(labels)
    
    # Infer num_classes if not provided
    if num_classes is None:
        num_classes = len(np.unique(labels))
    
    # Count class frequencies
    class_counts = Counter(labels)
    total_samples = len(labels)
    
    print(f"Dataset split across {num_classes} classes with {total_samples} total samples")
    print("\nClass distribution:")
    for class_idx in range(num_classes):
        count = class_counts.get(class_idx, 0)
        percentage = (count / total_samples * 100) if total_samples > 0 else 0
        print(f"  Class {class_idx}: {count:5d} samples ({percentage:5.2f}%)")
    
    # Calculate weights based on method
    weights = np.zeros(num_classes)
    
    if method == 'inverse_frequency':
        # w_i = total_samples / (num_classes * samples_in_class_i)
        # This is the most straightforward and commonly used method
        for i in range(num_classes):
            count = class_counts.get(i, 1)
            weights[i] = total_samples / (num_classes * count)
    
    elif method == 'effective_number':
        # As proposed in "Class-Balanced Loss Based on Effective Number of Samples"
        # w_i = (1 - beta) / (1 - beta^n_i)
        # where n_i is number of samples for class i, beta controls smoothing
        for i in range(num_classes):
            count = class_counts.get(i, 1)
            weights[i] = (1 - beta) / (1 - beta ** count)
    
    elif method == 'logarithmic':
        # w_i = 1 / log(1 + frequency_i)
        # Smoother than inverse frequency
        for i in range(num_classes):
            count = class_counts.get(i, 1)
            frequency = count / total_samples
            weights[i] = 1.0 / np.log(1 + frequency)
    
    # Normalize weights to sum to num_classes (optional but helps with learning rate)
    weights = weights / weights.sum() * num_classes
    
    # Convert to tensor
    weights_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    
    print(f"\nCalculated class weights ({method}):")
    for i in range(num_classes):
        print(f"  Class {i}: {weights_tensor[i].item():.4f}")
    print(f"Weight range: [{weights_tensor.min():.4f}, {weights_tensor.max():.4f}]")
    
    return weights_tensor


def get_weighted_cross_entropy_loss(dataset, num_classes=None, method='inverse_frequency', beta=0.9999,
                                   device='cuda', reduction='mean'):
    """
    Create a weighted CrossEntropyLoss based on class frequencies in dataset.
    
    Args:
        dataset: PyTorch dataset object
        num_classes: Number of classes
        method: Weight calculation method (see calculate_class_weights)
        beta: Beta parameter for effective_number method
        device: Device for weights
        reduction: Loss reduction method ('mean', 'sum', 'none')
    
    Returns:
        torch.nn.CrossEntropyLoss: Loss function with class weights
    """
    weights = calculate_class_weights(dataset, num_classes=num_classes, 
                                     method=method, beta=beta, device=device)
    
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=weights,
        reduction=reduction,
        label_smoothing=0.0  # Can be adjusted if needed
    )
    
    return loss_fn


def load_class_weights_from_file(filepath, num_classes=None, device='cuda'):
    """
    Load pre-calculated class weights from a JSON file.
    
    Args:
        filepath: Path to JSON file containing class weights as dict or list
        num_classes: Number of classes to expect
        device: Device for weights tensor
    
    Returns:
        torch.Tensor: Class weights
    """
    import json
    
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    if isinstance(data, dict):
        # Convert dict with string keys to tensor in order of keys
        weights = [data[str(i)] for i in range(num_classes)]
    else:
        # Assume it's already a list
        weights = data
    
    weights_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    return weights_tensor


def save_class_weights_to_file(weights, filepath, class_names=None):
    """
    Save calculated class weights to a JSON file for reproducibility.
    
    Args:
        weights: torch.Tensor or np.ndarray of class weights
        filepath: Path where to save weights
        class_names: Optional list of class names for the mapping
    """
    import json
    
    if isinstance(weights, torch.Tensor):
        weights = weights.cpu().numpy()
    
    weights_dict = {i: float(w) for i, w in enumerate(weights)}
    
    if class_names:
        weights_dict = {name: weights_dict[i] for i, name in enumerate(class_names)}
    
    with open(filepath, 'w') as f:
        json.dump(weights_dict, f, indent=2)
    
    print(f"Class weights saved to {filepath}")
