"""
Logging and metrics tracking module.
"""

import json
import os
from datetime import datetime
from collections import defaultdict


class MetricsTracker:
    """
    Track training and evaluation metrics over time.
    """
    
    def __init__(self, log_dir='logs'):
        """
        Initialize metrics tracker.
        
        Args:
            log_dir: Directory to save logs
        """
        self.log_dir = log_dir
        self.metrics = defaultdict(list)
        self.metadata = {}
        os.makedirs(log_dir, exist_ok=True)
        
    def add_metric(self, name, value, step=None):
        """
        Add a metric value.
        
        Args:
            name: Metric name
            value: Metric value
            step: Training step/epoch
        """
        entry = {'value': value, 'timestamp': datetime.now().isoformat()}
        if step is not None:
            entry['step'] = step
        self.metrics[name].append(entry)
        
    def add_metrics(self, metrics_dict, step=None):
        """
        Add multiple metrics at once.
        
        Args:
            metrics_dict: Dictionary of metric names and values
            step: Training step/epoch
        """
        for name, value in metrics_dict.items():
            self.add_metric(name, value, step)
            
    def get_metric(self, name):
        """
        Get all values for a metric.
        
        Args:
            name: Metric name
        
        Returns:
            List of metric values
        """
        return self.metrics.get(name, [])
    
    def get_latest(self, name):
        """
        Get the latest value for a metric.
        
        Args:
            name: Metric name
        
        Returns:
            Latest metric value or None
        """
        values = self.metrics.get(name, [])
        return values[-1]['value'] if values else None
    
    def save(self, filename='metrics.json'):
        """
        Save metrics to file.
        
        Args:
            filename: Filename to save to
        """
        data = {
            'metrics': dict(self.metrics),
            'metadata': self.metadata,
            'saved_at': datetime.now().isoformat()
        }
        
        filepath = os.path.join(self.log_dir, filename)
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Metrics saved to {filepath}")
        
    def load(self, filename='metrics.json'):
        """
        Load metrics from file.
        
        Args:
            filename: Filename to load from
        """
        filepath = os.path.join(self.log_dir, filename)
        
        if not os.path.exists(filepath):
            print(f"No metrics file found at {filepath}")
            return
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.metrics = defaultdict(list, data.get('metrics', {}))
        self.metadata = data.get('metadata', {})
        
        print(f"Metrics loaded from {filepath}")
        
    def set_metadata(self, key, value):
        """
        Set metadata.
        
        Args:
            key: Metadata key
            value: Metadata value
        """
        self.metadata[key] = value
        
    def summary(self):
        """
        Print summary of tracked metrics.
        """
        print("=" * 50)
        print("Metrics Summary")
        print("=" * 50)
        
        for name, values in self.metrics.items():
            if values:
                latest = values[-1]['value']
                print(f"{name}: {latest:.4f} (latest)")
        
        print("=" * 50)


class TrainingLogger:
    """
    Logger for training progress.
    """
    
    def __init__(self, log_file='training.log'):
        """
        Initialize training logger.
        
        Args:
            log_file: File to log to
        """
        self.log_file = log_file
        self.logs = []
        
    def log(self, message):
        """
        Log a message.
        
        Args:
            message: Message to log
        """
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_entry = f"[{timestamp}] {message}"
        self.logs.append(log_entry)
        
        print(log_entry)
        
    def log_epoch(self, epoch, train_loss, train_acc, test_acc=None):
        """
        Log epoch results.
        
        Args:
            epoch: Epoch number
            train_loss: Training loss
            train_acc: Training accuracy
            test_acc: Test accuracy (optional)
        """
        if test_acc is not None:
            message = f"Epoch {epoch}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%, Test Acc={test_acc:.2f}%"
        else:
            message = f"Epoch {epoch}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%"
        
        self.log(message)
        
    def save(self):
        """Save logs to file."""
        with open(self.log_file, 'w') as f:
            for log in self.logs:
                f.write(log + '\n')
        
        print(f"Logs saved to {self.log_file}")


def create_logger(name='training'):
    """
    Factory function to create a logger.
    
    Args:
        name: Logger name
    
    Returns:
        Logger instance
    """
    if name == 'training':
        return TrainingLogger()
    elif name == 'metrics':
        return MetricsTracker()
    else:
        raise ValueError(f"Unknown logger type: {name}")
