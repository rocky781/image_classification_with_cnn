"""
Evaluation module for CNN image classification models.

This module provides functions to evaluate model performance,
compute metrics, and analyze results.
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns


class Evaluator:
    """
    Class for evaluating model performance.
    """
    
    def __init__(self, model, device='cpu'):
        """
        Initialize the evaluator.
        
        Args:
            model: The trained CNN model
            device: Device to evaluate on
        """
        self.model = model.to(device)
        self.device = device
        self.model.eval()
        
    def predict(self, data_loader):
        """
        Make predictions on a data loader.
        
        Args:
            data_loader: Data loader
        
        Returns:
            predictions: List of predictions
            labels: List of true labels
        """
        predictions = []
        labels = []
        
        with torch.no_grad():
            for inputs, targets in data_loader:
                inputs = inputs.to(self.device)
                outputs = self.model(inputs)
                _, predicted = outputs.max(1)
                
                predictions.extend(predicted.cpu().numpy())
                labels.extend(targets.numpy())
        
        return np.array(predictions), np.array(labels)
    
    def compute_accuracy(self, data_loader):
        """
        Compute accuracy on a data loader.
        
        Args:
            data_loader: Data loader
        
        Returns:
            accuracy: Accuracy percentage
        """
        predictions, labels = self.predict(data_loader)
        correct = (predictions == labels).sum()
        total = len(labels)
        accuracy = 100.0 * correct / total
        return accuracy
    
    def compute_per_class_accuracy(self, data_loader, num_classes):
        """
        Compute per-class accuracy.
        
        Args:
            data_loader: Data loader
            num_classes: Number of classes
        
        Returns:
            per_class_acc: Dictionary of class accuracies
        """
        predictions, labels = self.predict(data_loader)
        per_class_acc = {}
        
        for class_idx in range(num_classes):
            class_mask = (labels == class_idx)
            if class_mask.sum() > 0:
                class_correct = (predictions[class_mask] == labels[class_mask]).sum()
                class_total = class_mask.sum()
                per_class_acc[class_idx] = 100.0 * class_correct / class_total
            else:
                per_class_acc[class_idx] = 0.0
        
        return per_class_acc
    
    def compute_confusion_matrix(self, data_loader, num_classes):
        """
        Compute confusion matrix.
        
        Args:
            data_loader: Data loader
            num_classes: Number of classes
        
        Returns:
            cm: Confusion matrix
        """
        predictions, labels = self.predict(data_loader)
        cm = confusion_matrix(labels, predictions, labels=list(range(num_classes)))
        return cm
    
    def get_classification_report(self, data_loader, class_names=None):
        """
        Get detailed classification report.
        
        Args:
            data_loader: Data loader
            class_names: List of class names
        
        Returns:
            report: Classification report string
        """
        predictions, labels = self.predict(data_loader)
        
        if class_names is None:
            class_names = [f"Class {i}" for i in range(len(np.unique(labels)))]
        
        report = classification_report(labels, predictions, target_names=class_names)
        return report
    
    def plot_confusion_matrix(self, data_loader, class_names, save_path=None):
        """
        Plot confusion matrix.
        
        Args:
            data_loader: Data loader
            class_names: List of class names
            save_path: Path to save the plot
        """
        cm = self.compute_confusion_matrix(data_loader, len(class_names))
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_per_class_accuracy(self, data_loader, class_names, save_path=None):
        """
        Plot per-class accuracy.
        
        Args:
            data_loader: Data loader
            class_names: List of class names
            save_path: Path to save the plot
        """
        per_class_acc = self.compute_per_class_accuracy(data_loader, len(class_names))
        
        plt.figure(figsize=(12, 6))
        classes = list(per_class_acc.keys())
        accuracies = [per_class_acc[c] for c in classes]
        
        plt.bar(range(len(class_names)), accuracies)
        plt.xticks(range(len(class_names)), class_names, rotation=45, ha='right')
        plt.xlabel('Class')
        plt.ylabel('Accuracy (%)')
        plt.title('Per-Class Accuracy')
        plt.ylim(0, 100)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Per-class accuracy plot saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


def evaluate_model(model, data_loader, device='cpu'):
    """
    Quick function to evaluate model accuracy.
    
    Args:
        model: The trained model
        data_loader: Data loader
        device: Device to evaluate on
    
    Returns:
        accuracy: Accuracy percentage
    """
    evaluator = Evaluator(model, device)
    return evaluator.compute_accuracy(data_loader)


def get_predictions(model, data_loader, device='cpu'):
    """
    Get model predictions.
    
    Args:
        model: The trained model
        data_loader: Data loader
        device: Device to evaluate on
    
    Returns:
        predictions, labels
    """
    evaluator = Evaluator(model, device)
    return evaluator.predict(data_loader)


if __name__ == '__main__':
    print("Evaluation module loaded successfully")
