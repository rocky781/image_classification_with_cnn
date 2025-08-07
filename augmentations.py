"""
Data augmentation module for image classification.

Provides various augmentation techniques to improve model generalization.
"""

import torch
import torchvision.transforms as transforms
import random
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


class RandomAugmentation:
    """
    Custom random augmentation that applies random transformations.
    """
    
    def __init__(self, p=0.5):
        """
        Initialize the augmentation.
        
        Args:
            p: Probability of applying augmentation
        """
        self.p = p
        
    def __call__(self, img):
        """Apply random augmentation."""
        if random.random() < self.p:
            # Random brightness
            if random.random() < 0.5:
                factor = random.uniform(0.7, 1.3)
                enhancer = ImageEnhance.Brightness(img)
                img = enhancer.enhance(factor)
            
            # Random contrast
            if random.random() < 0.5:
                factor = random.uniform(0.7, 1.3)
                enhancer = ImageEnhance.Contrast(img)
                img = enhancer.enhance(factor)
            
            # Random sharpness
            if random.random() < 0.5:
                factor = random.uniform(0.7, 1.3)
                enhancer = ImageEnhance.Sharpness(img)
                img = enhancer.enhance(factor)
            
            # Random rotation
            if random.random() < 0.5:
                angle = random.uniform(-15, 15)
                img = img.rotate(angle)
            
            # Random blur
            if random.random() < 0.3:
                img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))
        
        return img


def get_augmentation_transforms(dataset_name='cifar10', augment=True):
    """
    Get augmentation transforms for a dataset.
    
    Args:
        dataset_name: Name of the dataset
        augment: Whether to apply augmentation
    
    Returns:
        Composed transforms
    """
    if dataset_name == 'cifar10':
        if augment:
            return transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.RandomRotation(10),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
        else:
            return transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
    
    elif dataset_name == 'mnist' or dataset_name == 'fashion_mnist':
        if augment:
            return transforms.Compose([
                transforms.RandomRotation(15),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])
        else:
            return transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


class Cutout:
    """
    Cutout augmentation: randomly mask out square patches.
    """
    
    def __init__(self, n_holes=1, length=8):
        """
        Initialize Cutout.
        
        Args:
            n_holes: Number of holes to cut
            length: Length of the square hole
        """
        self.n_holes = n_holes
        self.length = length
        
    def __call__(self, img):
        """
        Apply Cutout to an image tensor.
        
        Args:
            img: Image tensor of shape (C, H, W)
        
        Returns:
            Image with cutout applied
        """
        h = img.size(1)
        w = img.size(2)
        
        mask = np.ones((h, w), np.float32)
        
        for _ in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)
            
            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)
            
            mask[y1:y2, x1:x2] = 0.0
        
        mask = torch.from_numpy(mask)
        mask = mask.expand_as(img)
        img = img * mask
        
        return img


class MixUp:
    """
    MixUp augmentation: blends two images and their labels.
    """
    
    def __init__(self, alpha=1.0):
        """
        Initialize MixUp.
        
        Args:
            alpha: Beta distribution parameter
        """
        self.alpha = alpha
        
    def __call__(self, x, y):
        """
        Apply MixUp to a batch.
        
        Args:
            x: Batch of images
            y: Batch of labels
        
        Returns:
            Mixed images and labels
        """
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
        
        batch_size = x.size(0)
        index = torch.randperm(batch_size)
        
        mixed_x = lam * x + (1 - lam) * x[index]
        y_a, y_b = y, y[index]
        
        return mixed_x, y_a, y_b, lam


class CutMix:
    """
    CutMix augmentation: cuts and pastes patches between images.
    """
    
    def __init__(self, alpha=1.0):
        """
        Initialize CutMix.
        
        Args:
            alpha: Beta distribution parameter
        """
        self.alpha = alpha
        
    def __call__(self, x, y):
        """
        Apply CutMix to a batch.
        
        Args:
            x: Batch of images
            y: Batch of labels
        
        Returns:
            Mixed images and labels
        """
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
            
        batch_size = x.size(0)
        index = torch.randperm(batch_size)
        
        # Get bounding box
        W = x.size(2)
        H = x.size(3)
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        # Apply CutMix
        x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
        
        # Adjust lambda
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
        
        y_a, y_b = y, y[index]
        
        return x, y_a, y_b, lam


def get_train_transforms(dataset='cifar10', use_cutout=False):
    """
    Get training transforms with optional Cutout.
    
    Args:
        dataset: Dataset name
        use_cutout: Whether to use Cutout
    
    Returns:
        Training transforms
    """
    transform = get_augmentation_transforms(dataset, augment=True)
    
    if use_cutout:
        transform.transforms.append(Cutout(n_holes=1, length=16))
    
    return transform
