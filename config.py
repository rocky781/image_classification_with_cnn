"""
Configuration file for image classification project.
Contains default hyperparameters and settings.
"""

# Model Configuration
MODEL_CONFIG = {
    'simple': {
        'num_classes': 10,
        'conv_channels': [16, 32, 64],
        'fc_hidden': 256,
        'dropout': 0.5
    },
    'advanced': {
        'num_classes': 10,
        'conv_channels': [64, 128],
        'fc_hidden': 128,
        'dropout': 0.5
    },
    'lenet': {
        'num_classes': 10,
        'conv_channels': [6, 16],
        'fc_hidden': [120, 84],
        'dropout': 0.0
    },
    'vgg': {
        'num_classes': 10,
        'conv_channels': [64, 128, 256],
        'fc_hidden': [512, 512],
        'dropout': 0.5
    }
}

# Training Configuration
TRAINING_CONFIG = {
    'batch_size': 32,
    'num_epochs': 10,
    'learning_rate': 0.001,
    'weight_decay': 0.0001,
    'momentum': 0.9,
    'optimizer': 'adam',
    'scheduler': 'step',
    'scheduler_config': {
        'step_size': 10,
        'gamma': 0.1
    }
}

# Data Configuration
DATA_CONFIG = {
    'dataset': 'cifar10',
    'data_dir': './data',
    'num_workers': 2,
    'augmentation': {
        'random_crop': True,
        'random_flip': True,
        'random_rotation': False,
        'color_jitter': False
    }
}

# Dataset Configuration
DATASETS = {
    'cifar10': {
        'num_classes': 10,
        'image_size': 32,
        'channels': 3,
        'mean': [0.5, 0.5, 0.5],
        'std': [0.5, 0.5, 0.5],
        'classes': ['plane', 'car', 'bird', 'cat', 'deer', 
                   'dog', 'frog', 'horse', 'ship', 'truck']
    },
    'mnist': {
        'num_classes': 10,
        'image_size': 28,
        'channels': 1,
        'mean': [0.5],
        'std': [0.5],
        'classes': [str(i) for i in range(10)]
    },
    'fashion_mnist': {
        'num_classes': 10,
        'image_size': 28,
        'channels': 1,
        'mean': [0.5],
        'std': [0.5],
        'classes': ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    }
}

# Output Configuration
OUTPUT_CONFIG = {
    'save_dir': 'outputs',
    'checkpoint_dir': 'checkpoints',
    'save_frequency': 5,
    'log_frequency': 100,
    'plot_results': True
}

# Device Configuration
DEVICE_CONFIG = {
    'use_cuda': True,
    'use_mps': False,
    'device': 'auto'
}

# Evaluation Configuration
EVAL_CONFIG = {
    'batch_size': 32,
    'compute_confusion_matrix': True,
    'compute_per_class_accuracy': True,
    'num_samples_visualize': 10
}
