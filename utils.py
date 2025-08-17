"""
Utility functions for image classification project.
"""

import torch
import random
import numpy as np
import os
import json
from datetime import datetime


def set_seed(seed=42):
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device():
    """
    Get the best available device.
    
    Returns:
        torch.device
    """
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def count_parameters(model):
    """
    Count total and trainable parameters.
    
    Args:
        model: PyTorch model
    
    Returns:
        total, trainable
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_checkpoint(model, optimizer, epoch, accuracy, filepath):
    """
    Save model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch: Current epoch
        accuracy: Current accuracy
        filepath: Path to save checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'accuracy': accuracy,
        'timestamp': datetime.now().isoformat()
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(model, optimizer, filepath, device='cpu'):
    """
    Load model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        filepath: Path to checkpoint
        device: Device to load to
    
    Returns:
        epoch, accuracy
    """
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    accuracy = checkpoint['accuracy']
    print(f"Checkpoint loaded from {filepath}")
    print(f"Epoch: {epoch}, Accuracy: {accuracy:.2f}%")
    return epoch, accuracy


def save_json(data, filepath):
    """
    Save data to JSON file.
    
    Args:
        data: Data to save
        filepath: Path to save file
    """
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"JSON saved to {filepath}")


def load_json(filepath):
    """
    Load data from JSON file.
    
    Args:
        filepath: Path to JSON file
    
    Returns:
        Loaded data
    """
    with open(filepath, 'r') as f:
        data = json.load(f)
    print(f"JSON loaded from {filepath}")
    return data


def create_output_directory(base_dir='outputs', experiment_name=None):
    """
    Create output directory with timestamp.
    
    Args:
        base_dir: Base directory name
        experiment_name: Experiment name
    
    Returns:
        Path to created directory
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if experiment_name:
        dir_name = f"{experiment_name}_{timestamp}"
    else:
        dir_name = timestamp
    
    output_dir = os.path.join(base_dir, dir_name)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Created output directory: {output_dir}")
    return output_dir


def print_model_summary(model, input_size=(1, 3, 32, 32)):
    """
    Print model summary.
    
    Args:
        model: PyTorch model
        input_size: Input tensor size
    """
    total_params, trainable_params = count_parameters(model)
    print("=" * 60)
    print("Model Summary")
    print("=" * 60)
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Non-trainable Parameters: {total_params - trainable_params:,}")
    print("=" * 60)


def format_time(seconds):
    """
    Format seconds to human-readable time.
    
    Args:
        seconds: Time in seconds
    
    Returns:
        Formatted time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def compute_accuracy(predictions, labels):
    """
    Compute accuracy from predictions and labels.
    
    Args:
        predictions: Model predictions
        labels: True labels
    
    Returns:
        Accuracy percentage
    """
    correct = (predictions == labels).sum()
    total = len(labels)
    return 100.0 * correct / total
