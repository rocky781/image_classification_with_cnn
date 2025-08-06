# Image Classification with CNN

A PyTorch-based Convolutional Neural Network (CNN) project for image classification. This project demonstrates building, training, and evaluating CNN models for image classification tasks.

## Project Overview

This project implements various CNN architectures for image classification using PyTorch. It supports multiple datasets (CIFAR-10, MNIST, Fashion-MNIST) and includes comprehensive training, evaluation, and visualization tools.

## Features

- Multiple CNN architectures (Simple, Advanced, LeNet, VGG-style)
- Support for CIFAR-10, MNIST, and Fashion-MNIST datasets
- Data augmentation and preprocessing
- Training with learning rate scheduling
- Model evaluation with confusion matrix and per-class accuracy
- Visualization of training history and predictionspoint saving and loading

## Installation

1. Create a virtual environment:
```bash
uv venv
source .venv
- Check/bin/activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

Or install with uv:
```bash
uv pip install torch torchvision
uv pip install -r requirements.txt
```

## Usage

### Basic Training

Train with default settings:
```bash
python main.py
```

### Custom Training

Train with custom parameters:
```bash
python main.py --model simple --epochs 20 --batch_size 64 --lr 0.0001
```

### Available Options

- `--model`: Model architecture (simple, advanced, lenet, vgg)
- `--dataset`: Dataset (cifar10, mnist, fashion_mnist)
- `--epochs`: Number of training epochs
- `--batch_size`: Batch size
- `--lr`: Learning rate
- `--optimizer`: Optimizer (adam, sgd, adamw)
- `--scheduler`: Learning rate scheduler (step, plateau, cosine, none)
- `--device`: Device (cpu, cuda, auto)

## Project Structure

```
image_classification_with_cnn/
├── main.py                 # Main training script
├── cnn_classifier.py      # CNN classifier with training loop
├── data_loader.py         # Data loading and preprocessing
├── models.py              # Model architectures
├── trainer.py             # Training utilities
├── evaluator.py          # Evaluation metrics
├── visualization.py      # Plotting and visualization
├── config.py             # Configuration settings
├── utils.py              # Utility functions
├── requirements.txt       # Python dependencies
└── README.md            # This file
```

## Model Architectures

### SimpleCNN
A basic CNN with 3 convolutional layers and 2 fully connected layers. Good for beginners.

### AdvancedCNN
A deeper CNN with residual connections and global average pooling.

### LeNet
Classic LeNet-5 architecture designed for MNIST digit classification.

### VGGStyleCNN
VGG-inspired architecture with multiple 3x3 convolutions.

## Examples

### Training with CIFAR-10

```bash
python main.py --model simple --dataset cifar10 --epochs 10
```

### Training with MNIST

```bash
python main.py --model lenet --dataset mnist --epochs 5
```

### Loading a Trained Model

```python
import torch
from models import get_model

model = get_model('simple', num_classes=10)
checkpoint = torch.load('outputs/final_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
```

## Results

The model achieves the following performance on CIFAR-10:

- SimpleCNN: ~70-75% accuracy
- AdvancedCNN: ~80-85% accuracy
- VGGStyleCNN: ~85-90% accuracy

## Technologies Used

- Python 3.8+
- PyTorch 2.0+
- torchvision
- NumPy
- Matplotlib
- scikit-learn
- Seaborn

## Learning Outcomes

This project helps understand:

- Convolutional Neural Networks (CNN)
- Image classification fundamentals
- Data augmentation techniques
- Model training and evaluation
- Hyperparameter tuning
- Deep learning best practices

## License

This project is for educational purposes.

## Acknowledgments

Based on the PyTorch Deep Learning Course by Daniel Bourke.
