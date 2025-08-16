"""
Training module for CNN image classification models.

This module handles:
- Model training loop
- Learning rate scheduling
- Checkpoint saving
- Training history tracking
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau, CosineAnnealingLR
import time
import os
from pathlib import Path


class Trainer:
    """
    Trainer class for handling model training.
    """
    
    def __init__(self, model, train_loader, test_loader, device='cpu'):
        """
        Initialize the trainer.
        
        Args:
            model: The CNN model to train
            train_loader: Training data loader
            test_loader: Test data loader
            device: Device to train on ('cpu' or 'cuda')
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'test_loss': [],
            'test_acc': [],
            'learning_rates': []
        }
        
    def train_epoch(self, criterion, optimizer):
        """
        Train for one epoch.
        
        Args:
            criterion: Loss function
            optimizer: Optimizer
        
        Returns:
            Average loss and accuracy for the epoch
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in self.train_loader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(inputs)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        avg_loss = running_loss / len(self.train_loader)
        accuracy = 100.0 * correct / total
        
        return avg_loss, accuracy
    
    def evaluate(self, criterion):
        """
        Evaluate the model on test data.
        
        Args:
            criterion: Loss function
        
        Returns:
            Average loss and accuracy
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in self.test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        avg_loss = running_loss / len(self.test_loader)
        accuracy = 100.0 * correct / total
        
        return avg_loss, accuracy
    
    def train(self, num_epochs, criterion, optimizer, scheduler=None, save_dir='checkpoints'):
        """
        Train the model for multiple epochs.
        
        Args:
            num_epochs: Number of epochs to train
            criterion: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler (optional)
            save_dir: Directory to save checkpoints
        
        Returns:
            Training history
        """
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        best_acc = 0.0
        
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            # Training
            train_loss, train_acc = self.train_epoch(criterion, optimizer)
            
            # Evaluation
            test_loss, test_acc = self.evaluate(criterion)
            
            # Update scheduler
            if scheduler:
                if isinstance(scheduler, ReduceLROnPlateau):
                    scheduler.step(test_loss)
                else:
                    scheduler.step()
                
                current_lr = optimizer.param_groups[0]['lr']
                self.history['learning_rates'].append(current_lr)
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['test_loss'].append(test_loss)
            self.history['test_acc'].append(test_acc)
            
            # Save best model
            if test_acc > best_acc:
                best_acc = test_acc
                self.save_checkpoint(os.path.join(save_dir, 'best_model.pth'), epoch, test_acc)
            
            epoch_time = time.time() - epoch_start
            
            print(f"Epoch [{epoch+1}/{num_epochs}] "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
                  f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}% | "
                  f"Time: {epoch_time:.2f}s")
        
        print(f"Training completed! Best test accuracy: {best_acc:.2f}%")
        return self.history
    
    def save_checkpoint(self, path, epoch, accuracy):
        """
        Save a model checkpoint.
        
        Args:
            path: Path to save the checkpoint
            epoch: Current epoch
            accuracy: Current accuracy
        """
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'accuracy': accuracy,
            'history': self.history
        }, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path):
        """
        Load a model checkpoint.
        
        Args:
            path: Path to the checkpoint
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.history = checkpoint['history']
        print(f"Checkpoint loaded from {path}")


def get_optimizer(model, optimizer_name='adam', lr=0.001, momentum=0.9, weight_decay=0.0001):
    """
    Get an optimizer for the model.
    
    Args:
        model: The model
        optimizer_name: Name of the optimizer ('adam', 'sgd', 'adamw')
        lr: Learning rate
        momentum: Momentum (for SGD)
        weight_decay: Weight decay
    
    Returns:
        The optimizer
    """
    if optimizer_name.lower() == 'adam':
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name.lower() == 'sgd':
        return optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    elif optimizer_name.lower() == 'adamw':
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


def get_scheduler(optimizer, scheduler_name='step', **kwargs):
    """
    Get a learning rate scheduler.
    
    Args:
        optimizer: The optimizer
        scheduler_name: Name of the scheduler ('step', 'plateau', 'cosine')
        **kwargs: Additional arguments for the scheduler
    
    Returns:
        The scheduler
    """
    if scheduler_name == 'step':
        step_size = kwargs.get('step_size', 10)
        gamma = kwargs.get('gamma', 0.1)
        return StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif scheduler_name == 'plateau':
        return ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
    elif scheduler_name == 'cosine':
        T_max = kwargs.get('T_max', 50)
        return CosineAnnealingLR(optimizer, T_max=T_max)
    else:
        return None


if __name__ == '__main__':
    # Test the trainer
    print("Trainer module loaded successfully")
