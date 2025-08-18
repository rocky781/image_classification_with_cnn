"""
Quick start guide for the project.
"""

# Quick Start Guide

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd image_classification_with_cnn

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Training

```python
from models import SimpleCNN
from data_loader import create_data_loader

# Load data
train_loader, test_loader, classes = create_data_loader('cifar10')

# Create model
model = SimpleCNN(num_classes=10)

# Train
# See train.py for complete training code
```

## Using the Main Script

```bash
# Train with default settings
python main.py

# Train with custom settings
python main.py --model simple --epochs 20 --batch_size 64

# Train on MNIST
python main.py --model lenet --dataset mnist --epochs 5
```

## Using the CLI

```bash
# Train a model
python cli.py train --model simple --epochs 10

# Make predictions
python cli.py predict --image photo.jpg

# Benchmark models
python cli.py benchmark
```

## Project Structure

- `main.py` - Main training script
- `train.py` - Simplified training
- `inference.py` - Inference on new images
- `models.py` - CNN architectures
- `data_loader.py` - Data loading
- `trainer.py` - Training utilities
- `evaluator.py` - Evaluation metrics
- `visualization.py` - Plotting utilities
- `config.py` - Configuration
- `utils.py` - Helper functions

## Available Models

- `simple` - Basic CNN
- `advanced` - CNN with residual connections
- `lenet` - LeNet-5 architecture
- `vgg` - VGG-style architecture

## Available Datasets

- `cifar10` - CIFAR-10 (default)
- `mnist` - MNIST digits
- `fashion_mnist` - Fashion-MNIST

## Tips

- Start with simple model and dataset
- Use GPU if available
- Monitor training loss
- Save checkpoints regularly
- Use data augmentation for better results
