"""
Hyperparameter optimization module.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from itertools import product
import random


class HyperparameterSpace:
    """
    Define hyperparameter search space.
    """
    
    def __init__(self):
        self.params = {}
        
    def add(self, name, values):
        """
        Add a hyperparameter.
        
        Args:
            name: Parameter name
            values: List of possible values
        """
        self.params[name] = values
        
    def sample(self):
        """
        Sample random hyperparameters.
        
        Returns:
            Dictionary of sampled hyperparameters
        """
        return {name: random.choice(values) for name, values in self.params.items()}
    
    def grid(self):
        """
        Generate all combinations of hyperparameters.
        
        Yields:
            Dictionaries of hyperparameters
        """
        keys = list(self.params.keys())
        values = list(self.params.values())
        
        for combination in product(*values):
            yield dict(zip(keys, combination))


def train_with_hyperparameters(model_class, train_loader, test_loader, 
                               hyperparameters, device='cpu'):
    """
    Train a model with given hyperparameters.
    
    Args:
        model_class: Model class to instantiate
        train_loader: Training data loader
        test_loader: Test data loader
        hyperparameters: Dictionary of hyperparameters
        device: Device to train on
    
    Returns:
        Test accuracy
    """
    # Create model
    model = model_class(num_classes=hyperparameters.get('num_classes', 10))
    model = model.to(device)
    
    # Get hyperparameters
    lr = hyperparameters.get('lr', 0.001)
    batch_size = hyperparameters.get('batch_size', 32)
    epochs = hyperparameters.get('epochs', 5)
    optimizer_name = hyperparameters.get('optimizer', 'adam')
    
    # Create optimizer
    if optimizer_name == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=lr)
    
    criterion = nn.CrossEntropyLoss()
    
    # Train
    for epoch in range(epochs):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    
    # Evaluate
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
    
    accuracy = 100.0 * correct / total
    return accuracy


def random_search(model_class, train_loader, test_loader, space, n_trials=10, device='cpu'):
    """
    Perform random search for hyperparameters.
    
    Args:
        model_class: Model class to instantiate
        train_loader: Training data loader
        test_loader: Test data loader
        space: Hyperparameter space
        n_trials: Number of trials
        device: Device to train on
    
    Returns:
        Best hyperparameters and accuracy
    """
    best_accuracy = 0.0
    best_params = None
    results = []
    
    for i in range(n_trials):
        params = space.sample()
        print(f"Trial {i+1}/{n_trials}: {params}")
        
        accuracy = train_with_hyperparameters(
            model_class, train_loader, test_loader, params, device
        )
        
        results.append({'params': params, 'accuracy': accuracy})
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_params = params
            
        print(f"  Accuracy: {accuracy:.2f}%")
    
    return best_params, best_accuracy, results


def grid_search(model_class, train_loader, test_loader, space, device='cpu'):
    """
    Perform grid search for hyperparameters.
    
    Args:
        model_class: Model class to instantiate
        train_loader: Training data loader
        test_loader: Test data loader
        space: Hyperparameter space
        device: Device to train on
    
    Returns:
        Best hyperparameters and accuracy
    """
    best_accuracy = 0.0
    best_params = None
    results = []
    total_trials = len(list(space.grid()))
    trial = 0
    
    for params in space.grid():
        trial += 1
        print(f"Trial {trial}/{total_trials}: {params}")
        
        accuracy = train_with_hyperparameters(
            model_class, train_loader, test_loader, params, device
        )
        
        results.append({'params': params, 'accuracy': accuracy})
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_params = params
            
        print(f"  Accuracy: {accuracy:.2f}%")
    
    return best_params, best_accuracy, results
