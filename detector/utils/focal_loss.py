"""
Focal Loss for handling class imbalance.
Based on: Lin et al., "Focal Loss for Dense Object Detection"
https://arxiv.org/abs/1708.02002
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    The focal loss applies a modulating term to the cross entropy loss in order to
    focus learning on negative hard examples.
    
    Args:
        alpha: Weighting factor in range (0,1) to balance positive vs negative examples
               or a list of weights for each class. Default: None (no weighting)
        gamma: Exponent of the modulating factor (1 - p_t) to balance easy vs hard examples.
               Recommended: 2.0
        reduction: 'mean' | 'sum' | 'none'. Default: 'mean'
        label_smoothing: Label smoothing value. Default: 0.0
    """
    
    def __init__(self, alpha=None, gamma=2.0, reduction='mean', label_smoothing=0.0):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        
        # Register alpha as buffer
        if alpha is not None:
            if isinstance(alpha, torch.Tensor):
                self.register_buffer('alpha', alpha.float())
            else:
                self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float32))
        else:
            self.alpha = None
        
        logger.info(f"FocalLoss initialized: gamma={gamma}, reduction={reduction}, "
                   f"label_smoothing={label_smoothing}")
        if self.alpha is not None:
            logger.info(f"Alpha weights shape: {self.alpha.shape}")
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: (N, C) logits tensor
            targets: (N,) targets tensor
        
        Returns:
            Focal loss value
        """
        # Get class probabilities
        p = F.softmax(inputs, dim=1)
        
        # Get class log probabilities with cross entropy
        ce_loss = F.cross_entropy(
            inputs, targets, 
            reduction='none', 
            weight=self.alpha,
            label_smoothing=self.label_smoothing
        )
        
        # Get probability of ground truth class
        p_t = p.gather(1, targets.view(-1, 1)).squeeze(1)
        
        # Compute focal loss: focal_loss = (1 - p_t)^gamma * ce_loss
        focal_weight = (1.0 - p_t) ** self.gamma
        focal_loss = focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:  # 'none'
            return focal_loss


def get_focal_loss(dataset=None, alpha=None, gamma=2.0, method='effective_number', beta=0.9999, device='cuda'):
    """
    Get focal loss with optional class weighting.
    
    Args:
        dataset: Dataset for computing class weights (optional)
        alpha: Class weights. If None and dataset provided, compute from dataset
        gamma: Focal parameter (2.0 recommended)
        method: Method for computing weights ('inverse_frequency', 'effective_number', 'logarithmic')
        beta: Beta parameter for effective_number method (default: 0.9999)
        device: Device to place weights on ('cuda' or 'cpu')
    
    Returns:
        FocalLoss instance
    """
    if alpha is None and dataset is not None:
        from detector.utils.class_weights import calculate_class_weights
        alpha = calculate_class_weights(dataset, method=method, beta=beta, device=device)
    
    loss_fn = FocalLoss(alpha=alpha, gamma=gamma, reduction='mean')
    return loss_fn.to(device=device)
