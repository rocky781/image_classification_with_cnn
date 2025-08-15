"""
Test module for CNN image classification project.
Contains unit tests and integration tests.
"""

import torch
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import SimpleCNN, AdvancedCNN, LeNet, VGGStyleCNN, get_model, count_parameters
from data_loader import ImageClassificationDataset


class TestModels:
    """Tests for model architectures."""
    
    def test_simple_cnn_creation(self):
        """Test SimpleCNN can be created."""
        model = SimpleCNN(num_classes=10)
        assert model is not None
        
    def test_simple_cnn_forward(self):
        """Test SimpleCNN forward pass."""
        model = SimpleCNN(num_classes=10)
        x = torch.randn(1, 3, 32, 32)
        output = model(x)
        assert output.shape == (1, 10)
        
    def test_simple_cnn_parameters(self):
        """Test SimpleCNN parameter count."""
        model = SimpleCNN(num_classes=10)
        total, trainable = count_parameters(model)
        assert total > 0
        assert trainable > 0
        
    def test_advanced_cnn_creation(self):
        """Test AdvancedCNN can be created."""
        model = AdvancedCNN(num_classes=10)
        assert model is not None
        
    def test_advanced_cnn_forward(self):
        """Test AdvancedCNN forward pass."""
        model = AdvancedCNN(num_classes=10)
        x = torch.randn(1, 3, 32, 32)
        output = model(x)
        assert output.shape == (1, 10)
        
    def test_lenet_creation(self):
        """Test LeNet can be created."""
        model = LeNet(num_classes=10)
        assert model is not None
        
    def test_lenet_forward(self):
        """Test LeNet forward pass."""
        model = LeNet(num_classes=10)
        x = torch.randn(1, 1, 28, 28)
        output = model(x)
        assert output.shape == (1, 10)
        
    def test_vgg_creation(self):
        """Test VGGStyleCNN can be created."""
        model = VGGStyleCNN(num_classes=10)
        assert model is not None
        
    def test_vgg_forward(self):
        """Test VGGStyleCNN forward pass."""
        model = VGGStyleCNN(num_classes=10)
        x = torch.randn(1, 3, 32, 32)
        output = model(x)
        assert output.shape == (1, 10)
        
    def test_get_model_function(self):
        """Test get_model factory function."""
        for model_name in ['simple', 'advanced', 'lenet', 'vgg']:
            model = get_model(model_name, num_classes=10)
            assert model is not None
            
    def test_different_num_classes(self):
        """Test models with different number of classes."""
        model = SimpleCNN(num_classes=5)
        x = torch.randn(1, 3, 32, 32)
        output = model(x)
        assert output.shape == (1, 5)


class TestDataLoader:
    """Tests for data loading."""
    
    def test_cifar10_dataset(self):
        """Test CIFAR-10 dataset loading."""
        dataset = ImageClassificationDataset('cifar10', batch_size=32)
        train_loader, test_loader = dataset.load_data('./data')
        assert train_loader is not None
        assert test_loader is not None
        assert dataset.get_class_names() is not None
        
    def test_mnist_dataset(self):
        """Test MNIST dataset loading."""
        dataset = ImageClassificationDataset('mnist', batch_size=32)
        train_loader, test_loader = dataset.load_data('./data')
        assert train_loader is not None
        assert test_loader is not None
        
    def test_transforms(self):
        """Test data transforms."""
        dataset = ImageClassificationDataset('cifar10', batch_size=32)
        train_transform = dataset.get_transforms(train=True)
        test_transform = dataset.get_transforms(train=False)
        assert train_transform is not None
        assert test_transform is not None


class TestTraining:
    """Tests for training functionality."""
    
    def test_training_step(self):
        """Test a single training step."""
        model = SimpleCNN(num_classes=10)
        x = torch.randn(4, 3, 32, 32)
        labels = torch.randint(0, 10, (4,))
        
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        model.train()
        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        assert loss.item() > 0
        
    def test_evaluation(self):
        """Test model evaluation."""
        model = SimpleCNN(num_classes=10)
        x = torch.randn(4, 3, 32, 32)
        
        model.eval()
        with torch.no_grad():
            outputs = model(x)
        
        assert outputs.shape == (4, 10)
        
    def test_model_save_load(self):
        """Test model saving and loading."""
        model1 = SimpleCNN(num_classes=10)
        x = torch.randn(1, 3, 32, 32)
        
        # Forward pass before saving
        output1 = model1(x)
        
        # Save model
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pth') as f:
            temp_path = f.name
            torch.save(model1.state_dict(), temp_path)
        
        # Load model
        model2 = SimpleCNN(num_classes=10)
        model2.load_state_dict(torch.load(temp_path, weights_only=True))
        
        # Forward pass after loading
        output2 = model2(x)
        
        # Cleanup
        os.remove(temp_path)
        
        # Outputs should be identical (deterministic)
        assert torch.allclose(output1, output2)


class TestUtils:
    """Tests for utility functions."""
    
    def test_device_selection(self):
        """Test device selection."""
        from utils import get_device
        device = get_device()
        assert device is not None
        
    def test_count_parameters(self):
        """Test parameter counting."""
        model = SimpleCNN(num_classes=10)
        total, trainable = count_parameters(model)
        assert total == trainable  # All params are trainable by default


def run_tests():
    """Run all tests."""
    pytest.main([__file__, '-v'])


if __name__ == '__main__':
    run_tests()
