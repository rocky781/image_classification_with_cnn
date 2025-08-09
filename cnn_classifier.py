"""
Image Classification with CNN - Project 17
This project demonstrates building a Convolutional Neural Network (CNN)
for image classification using PyTorch.

Based on the PyTorch Deep Learning Course by Daniel Bourke
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# Check if CUDA is available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Define transformations for the training and test data
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Load CIFAR-10 dataset
trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                        download=True, transform=train_transform)
testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                       download=True, transform=test_transform)

trainloader = DataLoader(trainset, batch_size=32, shuffle=True, num_workers=2)
testloader = DataLoader(testset, batch_size=32, shuffle=False, num_workers=2)

# CIFAR-10 class names
classes = ('plane', 'car', 'bird', 'cat', 'deer', 
           'dog', 'frog', 'horse', 'ship', 'truck')


class CNN(nn.Module):
    """
    Convolutional Neural Network for image classification.
    Architecture:
    - 2 Convolutional layers
    - 2 MaxPooling layers
    - 2 Fully connected layers
    - ReLU activations
    - Dropout for regularization
    """
    
    def __init__(self, num_classes=10):
        super(CNN, self).__init__()
        
        # First convolutional block
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Second convolutional block
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Third convolutional block
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        
        # Fully connected layers
        self.fc1 = nn.Linear(64 * 4 * 4, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)
        
        # Activation function
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # First conv block
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool1(x)
        
        # Second conv block
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool2(x)
        
        # Third conv block
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


def train_model(model, trainloader, criterion, optimizer, num_epochs=10):
    """
    Train the CNN model.
    
    Args:
        model: The CNN model
        trainloader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        num_epochs: Number of training epochs
    """
    print("Starting training...")
    
    for epoch in range(num_epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        
        for i, (inputs, labels) in enumerate(trainloader):
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            if (i + 1) % 100 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(trainloader)}], '
                      f'Loss: {running_loss/100:.4f}, Accuracy: {100.*correct/total:.2f}%')
                running_loss = 0.0
        
        epoch_acc = 100. * correct / total
        print(f'Epoch {epoch+1} completed - Accuracy: {epoch_acc:.2f}%')
    
    print("Training completed!")


def evaluate_model(model, testloader):
    """
    Evaluate the trained model on test data.
    
    Args:
        model: The trained CNN model
        testloader: Test data loader
    """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    accuracy = 100. * correct / total
    print(f'Test Accuracy: {accuracy:.2f}%')
    return accuracy


def show_sample_predictions(model, testloader, classes):
    """
    Display sample predictions on test data.
    
    Args:
        model: The trained CNN model
        testloader: Test data loader
        classes: List of class names
    """
    model.eval()
    dataiter = iter(testloader)
    images, labels = next(dataiter)
    
    images, labels = images.to(device), labels.to(device)
    outputs = model(images)
    _, predicted = outputs.max(1)
    
    print('GroundTruth: ', ' '.join(f'{classes[labels[j]]:5s}' for j in range(4)))
    print('Predicted:   ', ' '.join(f'{classes[predicted[j]]:5s}' for j in range(4)))


def main():
    """
    Main function to run the image classification pipeline.
    """
    # Hyperparameters
    num_classes = 10
    num_epochs = 10
    learning_rate = 0.001
    batch_size = 32
    
    # Initialize the model
    model = CNN(num_classes=num_classes).to(device)
    print(model)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total parameters: {total_params:,}')
    print(f'Trainable parameters: {trainable_params:,}')
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Train the model
    train_model(model, trainloader, criterion, optimizer, num_epochs)
    
    # Save the model
    torch.save(model.state_dict(), 'cnn_model.pth')
    print("Model saved to cnn_model.pth")
    
    # Evaluate the model
    evaluate_model(model, testloader)
    
    # Show sample predictions
    show_sample_predictions(model, testloader, classes)


if __name__ == '__main__':
    main()
