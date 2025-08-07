"""
Model comparison and benchmarking module.
"""

import torch
import time
import numpy as np
from models import get_model, count_parameters


def compare_model_sizes():
    """
    Compare sizes of different models.
    
    Returns:
        Dictionary of model sizes
    """
    models_to_compare = ['simple', 'advanced', 'lenet', 'vgg']
    results = {}
    
    for model_name in models_to_compare:
        model = get_model(model_name, num_classes=10)
        total, trainable = count_parameters(model)
        results[model_name] = {
            'total_params': total,
            'trainable_params': trainable,
            'size_mb': total * 4 / (1024 * 1024)  # Assuming float32
        }
    
    return results


def benchmark_model_inference(model, input_size=(1, 3, 32, 32), num_iterations=100):
    """
    Benchmark model inference speed.
    
    Args:
        model: The model to benchmark
        input_size: Input tensor size
        num_iterations: Number of iterations
    
    Returns:
        Dictionary of benchmark results
    """
    device = next(model.parameters()).device
    model.eval()
    
    # Warmup
    with torch.no_grad():
        x = torch.randn(input_size).to(device)
        for _ in range(10):
            _ = model(x)
    
    # Benchmark
    times = []
    with torch.no_grad():
        x = torch.randn(input_size).to(device)
        for _ in range(num_iterations):
            start = time.time()
            _ = model(x)
            times.append(time.time() - start)
    
    times = np.array(times) * 1000  # Convert to ms
    
    results = {
        'mean_ms': np.mean(times),
        'std_ms': np.std(times),
        'min_ms': np.min(times),
        'max_ms': np.max(times),
        'fps': 1000.0 / np.mean(times)
    }
    
    return results


def compare_inference_speeds():
    """
    Compare inference speeds of different models.
    
    Returns:
        Dictionary of inference speed results
    """
    models_to_compare = ['simple', 'advanced', 'lenet', 'vgg']
    results = {}
    
    for model_name in models_to_compare:
        print(f"Benchmarking {model_name}...")
        model = get_model(model_name, num_classes=10)
        model.eval()
        
        benchmark = benchmark_model_inference(model)
        results[model_name] = benchmark
        
        print(f"  Mean: {benchmark['mean_ms']:.2f}ms, FPS: {benchmark['fps']:.2f}")
    
    return results


def print_model_comparison():
    """Print model comparison table."""
    print("=" * 70)
    print("Model Comparison")
    print("=" * 70)
    
    sizes = compare_model_sizes()
    print("\nModel Sizes:")
    print("-" * 50)
    for model_name, info in sizes.items():
        print(f"{model_name:12s}: {info['total_params']:10,} params, {info['size_mb']:.2f} MB")
    
    print("\n" + "=" * 70)
    print("Model Inference Speeds:")
    print("-" * 50)
    
    speeds = compare_inference_speeds()
    print("\n" + "=" * 70)
    
    return sizes, speeds


if __name__ == '__main__':
    print_model_comparison()
