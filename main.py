"""
Main script to run the image classification with CNN.

This script ties together all the modules:
- data_loader: For loading and preprocessing data
- models: For defining the CNN architecture
- trainer: For training the model
- evaluator: For evaluating model performance
- visualization: For plotting results

Usage:
    python main.py --model simple --epochs 10 --batch_size 32
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys

# Import project modules
from data_loader import ImageClassificationDataset
from models import get_model, count_parameters
from trainer import Trainer, get_optimizer, get_scheduler
from evaluator import Evaluator
from visualization import plot_training_history, visualize_predictions, show_dataset_samples


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Image Classification with CNN')
    
    parser.add_argument('--model', type=str, default='simple',
                       choices=['simple', 'advanced', 'lenet', 'vgg'],
                       help='Model architecture')
    parser.add_argument('--dataset', type=str, default='cifar10',
                       choices=['cifar10', 'mnist', 'fashion_mnist'],
                       help='Dataset to use')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--optimizer', type=str, default='adam',
                       choices=['adam', 'sgd', 'adamw'],
                       help='Optimizer')
    parser.add_argument('--scheduler', type=str, default='step',
                       choices=['step', 'plateau', 'cosine', 'none'],
                       help='Learning rate scheduler')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (cpu, cuda, auto)')
    parser.add_argument('--save_dir', type=str, default='outputs',
                       help='Directory to save outputs')
    parser.add_argument('--num_classes', type=int, default=10,
                       help='Number of classes')
    
    return parser.parse_args()


def main():
    """Main function to run the image classification pipeline."""
    args = parse_args()
    
    # Set device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"=" * 60)
    print(f"Image Classification with CNN")
    print(f"=" * 60)
    print(f"Model: {args.model}")
    print(f"Dataset: {args.dataset}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Learning Rate: {args.lr}")
    print(f"Optimizer: {args.optimizer}")
    print(f"Device: {device}")
    print(f"=" * 60)
    
    # Create output directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load data
    print("\nLoading dataset...")
    dataset = ImageClassificationDataset(args.dataset, args.batch_size)
    train_loader, test_loader = dataset.load_data()
    class_names = dataset.get_class_names()
    
    # Show sample images
    print("\nShowing sample images from dataset...")
    show_dataset_samples(train_loader, class_names, 
                       save_path=os.path.join(args.save_dir, 'dataset_samples.png'))
    
    # Create model
    print(f"\nCreating {args.model} model...")
    model = get_model(args.model, num_classes=args.num_classes)
    model = model.to(device)
    
    # Print model info
    total_params, trainable_params = count_parameters(model)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Get optimizer and scheduler
    optimizer = get_optimizer(model, args.optimizer, args.lr)
    scheduler = get_scheduler(optimizer, args.scheduler) if args.scheduler != 'none' else None
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Create trainer
    trainer = Trainer(model, train_loader, test_loader, device)
    
    # Train model
    print("\nStarting training...")
    history = trainer.train(
        num_epochs=args.epochs,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        save_dir=os.path.join(args.save_dir, 'checkpoints')
    )
    
    # Plot training history
    print("\nPlotting training history...")
    plot_training_history(history, 
                         save_path=os.path.join(args.save_dir, 'training_history.png'))
    
    # Evaluate model
    print("\nEvaluating model...")
    evaluator = Evaluator(model, device)
    
    # Compute accuracy
    test_accuracy = evaluator.compute_accuracy(test_loader)
    print(f"Test Accuracy: {test_accuracy:.2f}%")
    
    # Per-class accuracy
    per_class_acc = evaluator.compute_per_class_accuracy(test_loader, args.num_classes)
    print("\nPer-Class Accuracy:")
    for class_idx, acc in per_class_acc.items():
        print(f"  {class_names[class_idx]}: {acc:.2f}%")
    
    # Plot confusion matrix
    evaluator.plot_confusion_matrix(test_loader, class_names,
                                  save_path=os.path.join(args.save_dir, 'confusion_matrix.png'))
    
    # Visualize predictions
    print("\nVisualizing predictions...")
    visualize_predictions(model, test_loader, class_names, 
                        device=device,
                        save_path=os.path.join(args.save_dir, 'predictions.png'))
    
    # Save model
    model_path = os.path.join(args.save_dir, 'final_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'args': args,
        'history': history,
        'test_accuracy': test_accuracy
    }, model_path)
    print(f"\nModel saved to {model_path}")
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)


if __name__ == '__main__':
    main()
