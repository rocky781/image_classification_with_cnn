"""
Dataset preparation utilities.
"""

import os
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, Subset
import numpy as np


class SubsetDataset(Dataset):
    """
    Create a subset of a dataset.
    """
    
    def __init__(self, dataset, indices):
        """
        Initialize subset dataset.
        
        Args:
            dataset: Original dataset
            indices: Indices to include
        """
        self.dataset = dataset
        self.indices = indices
        
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]


def split_dataset(dataset, train_ratio=0.8, val_ratio=0.1, shuffle=True):
    """
    Split a dataset into train, validation, and test sets.
    
    Args:
        dataset: Dataset to split
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
        shuffle: Whether to shuffle indices
    
    Returns:
        train_dataset, val_dataset, test_dataset
    """
    total_size = len(dataset)
    train_size = int(total_size * train_ratio)
    val_size = int(total_size * val_ratio)
    test_size = total_size - train_size - val_size
    
    indices = list(range(total_size))
    if shuffle:
        np.random.shuffle(indices)
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]
    
    train_dataset = SubsetDataset(dataset, train_indices)
    val_dataset = SubsetDataset(dataset, val_indices)
    test_dataset = SubsetDataset(dataset, test_indices)
    
    return train_dataset, val_dataset, test_dataset


def create_imbalanced_dataset(dataset, imbalance_ratio=0.5):
    """
    Create an imbalanced version of a dataset.
    
    Args:
        dataset: Original dataset
        imbalance_ratio: Ratio of samples to keep for later classes
    
    Returns:
        Imbalanced dataset
    """
    labels = []
    for i in range(len(dataset)):
        _, label = dataset[i]
        labels.append(label)
    
    unique_labels = np.unique(labels)
    num_classes = len(unique_labels)
    
    samples_per_class = {}
    for label in unique_labels:
        count = sum(1 for l in labels if l == label)
        samples_per_class[label] = count
    
    min_samples = min(samples_per_class.values())
    target_samples = int(min_samples * imbalance_ratio)
    
    indices = []
    for label in unique_labels:
        label_indices = [i for i, l in enumerate(labels) if l == label]
        if len(label_indices) > target_samples:
            label_indices = label_indices[:target_samples]
        indices.extend(label_indices)
    
    return SubsetDataset(dataset, indices)


def download_datasets(dataset_name='cifar10', data_dir='./data'):
    """
    Download datasets.
    
    Args:
        dataset_name: Name of the dataset
        data_dir: Directory to save datasets
    
    Returns:
        train_dataset, test_dataset
    """
    os.makedirs(data_dir, exist_ok=True)
    
    if dataset_name == 'cifar10':
        train_dataset = torchvision.datasets.CIFAR10(
            root=data_dir, train=True, download=True
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root=data_dir, train=False, download=True
        )
        
    elif dataset_name == 'mnist':
        train_dataset = torchvision.datasets.MNIST(
            root=data_dir, train=True, download=True
        )
        test_dataset = torchvision.datasets.MNIST(
            root=data_dir, train=False, download=True
        )
        
    elif dataset_name == 'fashion_mnist':
        train_dataset = torchvision.datasets.FashionMNIST(
            root=data_dir, train=True, download=True
        )
        test_dataset = torchvision.datasets.FashionMNIST(
            root=data_dir, train=False, download=True
        )
        
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return train_dataset, test_dataset
