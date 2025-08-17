"""
Visualization module for CNN image classification.

This module provides functions to visualize:
- Training history (loss and accuracy curves)
- Sample predictions
- Feature maps
- Model architecture
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import torchvision
from torchvision.utils import make_grid


def plot_training_history(history, save_path=None):
    """
    Plot training history (loss and accuracy curves).
    
    Args:
        history: Dictionary containing training history
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot loss
    axes[0].plot(history['train_loss'], label='Train Loss', marker='o')
    if 'test_loss' in history and history['test_loss']:
        axes[0].plot(history['test_loss'], label='Test Loss', marker='s')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Test Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot accuracy
    axes[1].plot(history['train_acc'], label='Train Accuracy', marker='o')
    if 'test_acc' in history and history['test_acc']:
        axes[1].plot(history['test_acc'], label='Test Accuracy', marker='s')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training and Test Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_learning_rate(history, save_path=None):
    """
    Plot learning rate schedule.
    
    Args:
        history: Dictionary containing training history
        save_path: Path to save the plot
    """
    if 'learning_rates' not in history or not history['learning_rates']:
        print("No learning rate history available")
        return
    
    plt.figure(figsize=(10, 5))
    plt.plot(history['learning_rates'], marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Learning rate plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_predictions(model, data_loader, class_names, num_images=10, device='cpu', save_path=None):
    """
    Visualize model predictions on sample images.
    
    Args:
        model: The trained model
        data_loader: Data loader
        class_names: List of class names
        num_images: Number of images to display
        device: Device
        save_path: Path to save the plot
    """
    model.eval()
    
    # Get a batch of images
    dataiter = iter(data_loader)
    images, labels = next(dataiter)
    
    # Make predictions
    images = images.to(device)
    outputs = model(images)
    _, predicted = outputs.max(1)
    
    # Select images to display
    num_images = min(num_images, images.size(0))
    
    # Denormalize images
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1).to(device)
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1).to(device)
    images = images * std + mean
    images = torch.clamp(images, 0, 1)
    
    # Create grid
    grid = make_grid(images[:num_images], nrow=5, normalize=False)
    grid = grid.permute(1, 2, 0).cpu().numpy()
    
    plt.figure(figsize=(12, 6))
    plt.imshow(grid)
    plt.axis('off')
    
    # Add labels
    title = 'Predicted: '
    for i in range(num_images):
        pred = class_names[predicted[i]]
        true = class_names[labels[i]]
        color = 'green' if predicted[i] == labels[i] else 'red'
        title += f'{i}:{pred}({true}) '
    
    plt.title(title)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Predictions visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def show_dataset_samples(data_loader, class_names=None, num_images=16, save_path=None):
    """
    Display sample images from the dataset.
    
    Args:
        data_loader: Data loader
        class_names: List of class names
        num_images: Number of images to display
        save_path: Path to save the plot
    """
    # Get a batch of images
    dataiter = iter(data_loader)
    images, labels = next(dataiter)
    
    # Denormalize
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    images = images * std + mean
    images = torch.clamp(images, 0, 1)
    
    # Create grid
    grid = make_grid(images[:num_images], nrow=4, normalize=False)
    grid = grid.permute(1, 2, 0).numpy()
    
    plt.figure(figsize=(10, 10))
    plt.imshow(grid)
    plt.axis('off')
    
    if class_names:
        title = ' '.join(class_names[j] for j in labels[:num_images])
        plt.title(title[:50] + '...' if len(title) > 50 else title)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Dataset samples saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_feature_maps(model, image, layer_indices=None, save_path=None):
    """
    Visualize feature maps from convolutional layers.
    
    Args:
        model: The model
        image: Input image tensor
        layer_indices: List of layer indices to visualize
        save_path: Path to save the plot
    """
    model.eval()
    
    # Register hooks to capture feature maps
    feature_maps = []
    
    def hook_fn(module, input, output):
        feature_maps.append(output)
    
    # Get all conv layers
    conv_layers = [module for module in model.modules() 
                   if isinstance(module, torch.nn.Conv2d)]
    
    if layer_indices is None:
        layer_indices = list(range(min(4, len(conv_layers))))
    
    # Register hooks
    hooks = []
    for idx in layer_indices:
        if idx < len(conv_layers):
            hooks.append(conv_layers[idx].register_forward_hook(hook_fn))
    
    # Forward pass
    with torch.no_grad():
        _ = model(image.unsqueeze(0).to(next(model.parameters()).device))
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    # Visualize feature maps
    num_layers = len(feature_maps)
    fig, axes = plt.subplots(1, num_layers, figsize=(4*num_layers, 4))
    
    if num_layers == 1:
        axes = [axes]
    
    for i, fmap in enumerate(feature_maps):
        fmap = fmap[0].cpu().numpy()
        num_channels = min(8, fmap.shape[0])
        
        for j in range(num_channels):
            axes[i].imshow(fmap[j], cmap='viridis')
            axes[i].axis('off')
            axes[i].set_title(f'Layer {layer_indices[i]}, Channel {j}')
            break
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature maps saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_model_summary(model, input_size=(1, 3, 32, 32), save_path=None):
    """
    Plot model architecture summary.
    
    Args:
        model: The model
        input_size: Input tensor size
        save_path: Path to save the plot
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    summary_text = f"""
Model Architecture Summary
=========================

Total Parameters: {total_params:,}
Trainable Parameters: {trainable_params:,}
Non-trainable Parameters: {total_params - trainable_params:,}

Layer Information:
------------------
"""
    
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:
            params = sum(p.numel() for p in module.parameters())
            summary_text += f"{name}: {module.__class__.__name__} - {params:,} params\n"
    
    plt.figure(figsize=(12, 8))
    plt.text(0.1, 0.5, summary_text, fontsize=10, fontfamily='monospace',
             verticalalignment='center')
    plt.axis('off')
    plt.title('Model Summary')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Model summary saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


if __name__ == '__main__':
    print("Visualization module loaded successfully")
