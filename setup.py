"""
Project setup and initialization module.
"""

import os
import sys


def check_environment():
    """
    Check if all required packages are installed.
    """
    required_packages = [
        'torch',
        'torchvision',
        'numpy',
        'matplotlib',
        'scikit-learn',
        'PIL'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"Missing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("All required packages are installed!")
    return True


def check_cuda():
    """
    Check if CUDA is available.
    """
    try:
        import torch
        if torch.cuda.is_available():
            print(f"CUDA is available!")
            print(f"Device: {torch.cuda.get_device_name(0)}")
            print(f"Device count: {torch.cuda.device_count()}")
        else:
            print("CUDA is not available. Using CPU.")
    except ImportError:
        print("PyTorch not installed. Cannot check CUDA.")


def setup_directories():
    """
    Create necessary directories.
    """
    directories = [
        'data',
        'outputs',
        'logs',
        'checkpoints'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("Directories created successfully!")


def print_system_info():
    """
    Print system information.
    """
    print("=" * 50)
    print("System Information")
    print("=" * 50)
    
    import platform
    print(f"Python version: {platform.python_version()}")
    print(f"Platform: {platform.platform()}")
    
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
    except ImportError:
        print("PyTorch: Not installed")
    
    print("=" * 50)


def initialize():
    """
    Initialize the project environment.
    """
    print("Initializing Image Classification with CNN...")
    print()
    
    setup_directories()
    print_system_info()
    check_cuda()
    check_environment()
    
    print()
    print("Initialization complete!")
    print("Run 'python main.py' to start training.")


if __name__ == '__main__':
    initialize()
