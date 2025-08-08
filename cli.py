"""
CLI module for easy command-line interface.
"""

import argparse
import sys
import torch

from models import get_model
from data_loader import create_data_loader
from config import DATASETS


def train_command(args):
    """Handle train command."""
    print("Training command executed")
    from train import main as train_main
    sys.argv = ['train.py']
    if args.model:
        sys.argv.extend(['--model', args.model])
    if args.dataset:
        sys.argv.extend(['--dataset', args.dataset])
    if args.epochs:
        sys.argv.extend(['--epochs', str(args.epochs)])
    if args.batch_size:
        sys.argv.extend(['--batch_size', str(args.batch_size)])
    if args.lr:
        sys.argv.extend(['--lr', str(args.lr)])
    train_main()


def evaluate_command(args):
    """Handle evaluate command."""
    print(f"Evaluating model: {args.model_path}")
    print("Evaluation command executed")


def predict_command(args):
    """Handle predict command."""
    print(f"Predicting on image: {args.image}")
    from inference import main as inference_main
    sys.argv = ['inference.py', '--image', args.image]
    if args.model_path:
        sys.argv.extend(['--model_path', args.model_path])
    if args.dataset:
        sys.argv.extend(['--dataset', args.dataset])
    inference_main()


def benchmark_command(args):
    """Handle benchmark command."""
    print("Running benchmark...")
    from benchmark import print_model_comparison
    print_model_comparison()


def info_command(args):
    """Handle info command."""
    print("=" * 50)
    print("Image Classification with CNN")
    print("=" * 50)
    print("\nAvailable Models:")
    for model in ['simple', 'advanced', 'lenet', 'vgg']:
        print(f"  - {model}")
    
    print("\nAvailable Datasets:")
    for dataset in DATASETS.keys():
        print(f"  - {dataset}")
    
    print("\nUsage Examples:")
    print("  python cli.py train --model simple --epochs 10")
    print("  python cli.py predict --image image.jpg")
    print("  python cli.py benchmark")
    print("=" * 50)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Image Classification with CNN - CLI',
        prog='cli.py'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    #(dest='command', Train command
    train_parser = subparsers.add_parser('train', help='Train a model')
    train_parser.add_argument('--model', type=str, default='simple',
                             choices=['simple', 'advanced', 'lenet', 'vgg'])
    train_parser.add_argument('--dataset', type=str, default='cifar10',
                             choices=['cifar10', 'mnist', 'fashion_mnist'])
    train_parser.add_argument('--epochs', type=int, default=10)
    train_parser.add_argument('--batch_size', type=int, default=32)
    train_parser.add_argument('--lr', type=float, default=0.001)
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate a model')
    eval_parser.add_argument('--model_path', type=str, required=True)
    eval_parser.add_argument('--dataset', type=str, default='cifar10')
    
    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Make a prediction')
    predict_parser.add_argument('--image', type=str, required=True)
    predict_parser.add_argument('--model_path', type=str,
                               default='outputs/final_model.pth')
    predict_parser.add_argument('--dataset', type=str, default='cifar10')
    
    # Benchmark command
    subparsers.add_parser('benchmark', help='Benchmark models')
    
    # Info command
    subparsers.add_parser('info', help='Show information')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train_command(args)
    elif args.command == 'evaluate':
        evaluate_command(args)
    elif args.command == 'predict':
        predict_command(args)
    elif args.command == 'benchmark':
        benchmark_command(args)
    elif args.command == 'info':
        info_command(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
