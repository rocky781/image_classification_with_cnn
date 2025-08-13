"""
Loss functions module for image classification.

Contains various loss functions for training CNN models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothingLoss(nn.Module):
    """
    Label smoothing cross entropy loss.
    Helps prevent overconfidence and improve generalization.
    """
    
    def __init__(self, num_classes, smoothing=0.1):
        """
        Initialize label smoothing loss.
        
        Args:
            num_classes: Number of classes
            smoothing: Smoothing parameter (0.0 to 1.0)
        """
        super(LabelSmoothingLoss, self).__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
        
    def forward(self, pred, target):
        """
        Compute label smoothing loss.
        
        Args:
            pred: Predictions (logits)
            target: Ground truth labels
        
        Returns:
            Loss value
        """
        pred = pred.log_softmax(dim=-1)
        
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
        
        return torch.mean(torch.sum(-true_dist * pred, dim=-1))


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    Focuses training on hard examples.
    """
    
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        """
        Initialize focal loss.
        
        Args:
            alpha: Weighting factor
            gamma: Focusing parameter
            reduction: Reduction method ('mean', 'sum', 'none')
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, pred, target):
        """
        Compute focal loss.
        
        Args:
            pred: Predictions (logits)
            target: Ground truth labels
        
        Returns:
            Loss value
        """
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        p_t = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - p_t) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class MixUpLoss(nn.Module):
    """
    Loss function for MixUp augmentation.
    """
    
    def __init__(self, criterion):
        """
        Initialize MixUp loss.
        
        Args:
            criterion: Base loss function
        """
        super(MixUpLoss, self).__init__()
        self.criterion = criterion
        
    def forward(self, pred, y_a, y_b, lam):
        """
        Compute MixUp loss.
        
        Args:
            pred: Predictions
            y_a: Labels for first set
            y_b: Labels for second set
            lam: Mixing coefficient
        
        Returns:
            Mixed loss
        """
        return lam * self.criterion(pred, y_a) + (1 - lam) * self.criterion(pred, y_b)


class CutMixLoss(nn.Module):
    """
    Loss function for CutMix augmentation.
    """
    
    def __init__(self, criterion):
        """
        Initialize CutMix loss.
        
        Args:
            criterion: Base loss function
        """
        super(CutMixLoss, self).__init__()
        self.criterion = criterion
        
    def forward(self, pred, y_a, y_b, lam):
        """
        Compute CutMix loss.
        
        Args:
            pred: Predictions
            y_a: Labels for first set
            y_b: Labels for second set
            lam: Mixing coefficient
        
        Returns:
            Mixed loss
        """
        return lam * self.criterion(pred, y_a) + (1 - lam) * self.criterion(pred, y_b)


def get_loss_function(loss_name='cross_entropy', num_classes=10, **kwargs):
    """
    Get a loss function by name.
    
    Args:
        loss_name: Name of the loss function
        num_classes: Number of classes (for label smoothing)
        **kwargs: Additional arguments
    
    Returns:
        Loss function
    """
    if loss_name == 'cross_entropy':
        return nn.CrossEntropyLoss()
    elif loss_name == 'label_smoothing':
        smoothing = kwargs.get('smoothing', 0.1)
        return LabelSmoothingLoss(num_classes, smoothing)
    elif loss_name == 'focal':
        alpha = kwargs.get('alpha', 1.0)
        gamma = kwargs.get('gamma', 2.0)
        return FocalLoss(alpha, gamma)
    elif loss_name == 'mixup':
        base_criterion = nn.CrossEntropyLoss()
        return MixUpLoss(base_criterion)
    elif loss_name == 'cutmix':
        base_criterion = nn.CrossEntropyLoss()
        return CutMixLoss(base_criterion)
    else:
        raise ValueError(f"Unknown loss function: {loss_name}")
