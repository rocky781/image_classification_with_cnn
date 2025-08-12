"""
Inference script for image classification with CNN.

This script loads a trained model and performs inference on new images.
"""

import torch
import torchvision.transforms as transforms
from PIL import Image
import argparse
import os
import sys

from models import get_model
from config import DATASETS


def load_model(model_path, model_name='simple', num_classes=10, device='cpu'):
    """
    Load a trained model from checkpoint.
    
    Args:
        model_path: Path to the saved model
        model_name: Model architecture name
        num_classes: Number of classes
        device: Device to load model on
    
    Returns:
        Loaded model
    """
    model = get_model(model_name, num_classes=num_classes)
    
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    return model


def preprocess_image(image_path, image_size=32, channels=3):
    """
    Preprocess an image for inference.
    
    Args:
        image_path: Path to the image
        image_size: Target image size
        channels: Number of color channels
    
    Returns:
        Preprocessed tensor
    """
    transform_list = []
    
    # Add resizing
    transform_list.append(transforms.Resize((image_size, image_size)))
    
    # Convert to tensor and normalize
    if channels == 1:
        transform_list.extend([
            transforms.Grayscale(),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
    else:
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
    
    transform = transforms.Compose(transform_list)
    
    image = Image.open(image_path)
    image_tensor = transform(image).unsqueeze(0)
    
    return image_tensor


def predict(model, image_tensor, class_names, device='cpu'):
    """
    Make prediction on an image.
    
    Args:
        model: Trained model
        image_tensor: Preprocessed image tensor
        class_names: List of class names
        device: Device to run inference on
    
    Returns:
        Predicted class and confidence
    """
    model.eval()
    image_tensor = image_tensor.to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = probabilities.max(1)
    
    predicted_class = class_names[predicted.item()]
    confidence_score = confidence.item()
    
    return predicted_class, confidence_score


def predict_batch(model, image_tensors, class_names, device='cpu'):
    """
    Make predictions on a batch of images.
    
    Args:
        model: Trained model
        image_tensors: Batch of preprocessed image tensors
        class_names: List of class names
        device: Device to run inference on
    
    Returns:
        List of predictions
    """
    model.eval()
    image_tensors = image_tensors.to(device)
    
    with torch.no_grad():
        outputs = model(image_tensors)
        probabilities = torch.softmax(outputs, dim=1)
        confidences, predictions = probabilities.max(1)
    
    results = []
    for i in range(len(predictions)):
        predicted_class = class_names[predictions[i].item()]
        confidence = confidences[i].item()
        results.append((predicted_class, confidence))
    
    return results


def main():
    """Main function for inference."""
    parser = argparse.ArgumentParser(description='CNN Image Classification Inference')
    parser.add_argument('--image', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--model_path', type=str, default='outputs/final_model.pth',
                       help='Path to trained model')
    parser.add_argument('--model', type=str, default='simple',
                       choices=['simple', 'advanced', 'lenet', 'vgg'],
                       help='Model architecture')
    parser.add_argument('--dataset', type=str, default='cifar10',
                       choices=['cifar10', 'mnist', 'fashion_mnist'],
                       help='Dataset used for training')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device to use')
    
    args = parser.parse_args()
    
    # Get dataset config
    dataset_config = DATASETS[args.dataset]
    class_names = dataset_config['classes']
    image_size = dataset_config['image_size']
    channels = dataset_config['channels']
    num_classes = dataset_config['num_classes']
    
    print(f"Loading model from {args.model_path}...")
    model = load_model(args.model_path, args.model, num_classes, args.device)
    print("Model loaded successfully!")
    
    print(f"\nClass names: {class_names}")
    print(f"Image size: {image_size}x{image_size}")
    print(f"Channels: {channels}")
    
    # Preprocess image
    print(f"\nProcessing image: {args.image}")
    image_tensor = preprocess_image(args.image, image_size, channels)
    
    # Make prediction
    predicted_class, confidence = predict(model, image_tensor, class_names, args.device)
    
    print(f"\nPrediction: {predicted_class}")
    print(f"Confidence: {confidence * 100:.2f}%")


if __name__ == '__main__':
    main()
