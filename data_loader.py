"""
Data loading and preprocessing module for image classification.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as transforms
import os


class ImageClassificationDataset:
    """
    Handles loading and preprocessing of image datasets.
    Supports CIFAR-10, MNIST, and custom datasets.
    """
    
    def __init__(self, dataset_name='cifar10', batch_size=32, num_workers=2):
        """
        Initialize the dataset.
        
        Args:
            dataset_name: Name of the dataset ('cifar10', 'mnist', 'fashion_mnist')
            batch_size: Batch size for data loaders
            num_workers: Number of worker processes for data loading
        """
        self.dataset_name = dataset_name
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_loader = None
        self.test_loader = None
        self.classes = None
        
    def get_transforms(self, train=True):
        """
        Get data transforms for training or test data.
        
        Args:
            train: Whether to get training transforms (with augmentation)
        """
        if self.dataset_name == 'cifar10':
            if train:
                return transforms.Compose([
                    transforms.RandomCrop(32, padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                ])
            else:
                return transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                ])
        elif self.dataset_name == 'mnist' or self.dataset_name == 'fashion_mnist':
            if train:
                return transforms.Compose([
                    transforms.RandomRotation(10),
                    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,))
                ])
            else:
                return transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,))
                ])
        else:
            raise ValueError(f"Unknown dataset: {self.dataset_name}")
    
    def load_data(self, data_dir='./data'):
        """
        Load the dataset.
        
        Args:
            data_dir: Directory to store the dataset
        """
        os.makedirs(data_dir, exist_ok=True)
        
        if self.dataset_name == 'cifar10':
            train_transform = self.get_transforms(train=True)
            test_transform = self.get_transforms(train=False)
            
            trainset = torchvision.datasets.CIFAR10(
                root=data_dir, train=True, download=True, transform=train_transform
            )
            testset = torchvision.datasets.CIFAR10(
                root=data_dir, train=False, download=True, transform=test_transform
            )
            self.classes = ('plane', 'car', 'bird', 'cat', 'deer', 
                          'dog', 'frog', 'horse', 'ship', 'truck')
            
        elif self.dataset_name == 'mnist':
            train_transform = self.get_transforms(train=True)
            test_transform = self.get_transforms(train=False)
            
            trainset = torchvision.datasets.MNIST(
                root=data_dir, train=True, download=True, transform=train_transform
            )
            testset = torchvision.datasets.MNIST(
                root=data_dir, train=False, download=True, transform=test_transform
            )
            self.classes = tuple(str(i) for i in range(10))
            
        elif self.dataset_name == 'fashion_mnist':
            train_transform = self.get_transforms(train=True)
            test_transform = self.get_transforms(train=False)
            
            trainset = torchvision.datasets.FashionMNIST(
                root=data_dir, train=True, download=True, transform=train_transform
            )
            testset = torchvision.datasets.FashionMNIST(
                root=data_dir, train=False, download=True, transform=test_transform
            )
            self.classes = ('T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                          'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot')
        
        self.train_loader = DataLoader(
            trainset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers
        )
        self.test_loader = DataLoader(
            testset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers
        )
        
        print(f"Loaded {self.dataset_name} dataset:")
        print(f"  Training samples: {len(trainset)}")
        print(f"  Test samples: {len(testset)}")
        print(f"  Classes: {len(self.classes)}")
        
        return self.train_loader, self.test_loader
    
    def get_class_names(self):
        """Return the class names."""
        return self.classes


def create_data_loader(dataset_name='cifar10', batch_size=32, data_dir='./data'):
    """
    Factory function to create data loaders.
    
    Args:
        dataset_name: Name of the dataset
        batch_size: Batch size
        data_dir: Directory for data
    
    Returns:
        train_loader, test_loader, classes
    """
    dataset = ImageClassificationDataset(dataset_name, batch_size)
    train_loader, test_loader = dataset.load_data(data_dir)
    return train_loader, test_loader, dataset.get_class_names()


if __name__ == '__main__':
    # Test the data loader
    loader = ImageClassificationDataset('cifar10', batch_size=32)
    train_loader, test_loader = loader.load_data()
    print(f"Train batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")
