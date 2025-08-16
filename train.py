"""
Training script for quick training without main.py complexity.
Simplified interface for training CNN models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import time
import os

from data_loader import create_data_loader
from models import get_model, count_parameters
from config import TRAINING_CONFIG, MODEL_CONFIG


def train_model(model, train_loader, test_loader, device, num_epochs=10, lr=0.001):
    """
    Train the model.
    
    Args:
        model: CNN model
        train_loader: Training data loader
        test_loader: Test data loader
        device: Device to train on
        num_epochs: Number of epochs
        lr: Learning rate
    
    Returns:
        Training history
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'test_acc': []
    }
    
    best_acc = 0.0
    
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # Training
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        train_loss = running_loss / len(train_loader)
        train_acc = 100.0 * correct / total
        
        # Evaluation
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        test_acc = 100.0 * correct / total
        
        scheduler.step()
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        
        epoch_time = time.time() - start_time
        
        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
              f"Test Acc: {test_acc:.2f}%, Time: {epoch_time:.2f}s")
        
        if test_acc > best_acc:
            best_acc = test_acc
    
    print(f"\nBest Test Accuracy: {best_acc:.2f}%")
    return history


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Quick CNN Training')
    parser.add_argument('--model', type=str, default='simple',
                       choices=['simple', 'advanced', 'lenet', 'vgg'])
    parser.add_argument('--dataset', type=str, default='cifar10',
                       choices=['cifar10', 'mnist', 'fashion_mnist'])
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--save_model', type=str, default=None,
                       help='Path to save model')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Device: {device}")
    print(f"Model: {args.model}")
    print(f"Dataset: {args.dataset}")
    print(f"Epochs: {args.epochs}")
    
    # Load data
    print("\nLoading data...")
    train_loader, test_loader, classes = create_data_loader(
        args.dataset, args.batch_size
    )
    
    # Create model
    print("\nCreating model...")
    model = get_model(args.model, num_classes=len(classes))
    model = model.to(device)
    
    total_params, trainable_params = count_parameters(model)
    print(f"Parameters: {total_params:,}")
    
    # Train
    print("\nTraining...")
    history = train_model(
        model, train_loader, test_loader, device,
        num_epochs=args.epochs, lr=args.lr
    )
    
    # Save model
    if args.save_model:
        os.makedirs(os.path.dirname(args.save_model), exist_ok=True)
        torch.save(model.state_dict(), args.save_model)
        print(f"\nModel saved to {args.save_model}")


if __name__ == '__main__':
    main()
