"""
Export utilities for deploying trained models.
"""

import torch
import torch.nn as nn
import json
import os


def export_to_torchscript(model, input_shape=(1, 3, 32, 32), save_path='model.pt'):
    """
    Export model to TorchScript format.
    
    Args:
        model: PyTorch model
        input_shape: Input tensor shape
        save_path: Path to save the model
    
    Returns:
        Exported model
    """
    model.eval()
    example_input = torch.randn(input_shape)
    
    traced_model = torch.jit.trace(model, example_input)
    traced_model.save(save_path)
    
    print(f"Model exported to {save_path}")
    return traced_model


def export_to_onnx(model, input_shape=(1, 3, 32, 32), save_path='model.onnx'):
    """
    Export model to ONNX format.
    
    Args:
        model: PyTorch model
        input_shape: Input tensor shape
        save_path: Path to save the model
    """
    model.eval()
    example_input = torch.randn(input_shape)
    
    torch.onnx.export(
        model,
        example_input,
        save_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"Model exported to {save_path}")


def export_model_info(model, config, save_path='model_info.json'):
    """
    Export model configuration and metadata.
    
    Args:
        model: PyTorch model
        config: Model configuration
        save_path: Path to save the info
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    info = {
        'model_type': model.__class__.__name__,
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params,
        'config': config,
        'layers': []
    }
    
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:
            info['layers'].append({
                'name': name,
                'type': module.__class__.__name__,
                'parameters': sum(p.numel() for p in module.parameters())
            })
    
    with open(save_path, 'w') as f:
        json.dump(info, f, indent=2)
    
    print(f"Model info saved to {save_path}")


def load_torchscript_model(model_path, model_class, num_classes=10):
    """
    Load a TorchScript model.
    
    Args:
        model_path: Path to TorchScript model
        model_class: Model class
        num_classes: Number of classes
    
    Returns:
        Loaded model
    """
    model = model_class(num_classes=num_classes)
    model = torch.jit.load(model_path)
    model.eval()
    
    print(f"Model loaded from {model_path}")
    return model


def load_onnx_model(model_path):
    """
    Load an ONNX model for inference.
    
    Args:
        model_path: Path to ONNX model
    
    Returns:
        ONNX InferenceSession
    """
    import onnxruntime as ort
    
    session = ort.InferenceSession(model_path)
    print(f"ONNX model loaded from {model_path}")
    return session
