"""
Training with callbacks module.
"""

import torch
import time


class EarlyStopping:
    """
    Early stopping callback to stop training when validation loss stops improving.
    """
    
    def __init__(self, patience=5, min_delta=0.0):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False
        
    def __call__(self, val_loss):
        """
        Check if training should stop.
        
        Args:
            val_loss: Current validation loss
        
        Returns:
            True if training should stop
        """
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        
        return self.should_stop
    
    def reset(self):
        """Reset the early stopping state."""
        self.counter = 0
        self.best_loss = None
        self.should_stop = False


class ModelCheckpoint:
    """
    Save model checkpoints during training.
    """
    
    def __init__(self, filepath, monitor='val_loss', mode='min', save_best_only=True):
        """
        Initialize model checkpoint.
        
        Args:
            filepath: Path to save checkpoint
            monitor: Metric to monitor
            mode: 'min' or 'max'
            save_best_only: Only save when monitored metric improves
        """
        self.filepath = filepath
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.best = None
        
    def __call__(self, model, epoch, metric_value):
        """
        Save checkpoint if conditions are met.
        
        Args:
            model: Model to save
            epoch: Current epoch
            metric_value: Current metric value
        """
        if self.save_best_only:
            if self.best is None:
                self.best = metric_value
                self._save_checkpoint(model, epoch, metric_value)
            elif self.mode == 'min' and metric_value < self.best:
                self.best = metric_value
                self._save_checkpoint(model, epoch, metric_value)
            elif self.mode == 'max' and metric_value > self.best:
                self.best = metric_value
                self._save_checkpoint(model, epoch, metric_value)
        else:
            self._save_checkpoint(model, epoch, metric_value)
    
    def _save_checkpoint(self, model, epoch, metric_value):
        """Save the checkpoint."""
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            self.monitor: metric_value
        }, self.filepath)
        print(f"Checkpoint saved at epoch {epoch+1} with {self.monitor}={metric_value:.4f}")


class LearningRateScheduler:
    """
    Custom learning rate scheduler callback.
    """
    
    def __init__(self, scheduler):
        """
        Initialize LR scheduler.
        
        Args:
            scheduler: PyTorch learning rate scheduler
        """
        self.scheduler = scheduler
        
    def __call__(self, epoch, metrics=None):
        """
        Update learning rate.
        
        Args:
            epoch: Current epoch
            metrics: Current metrics (optional)
        """
        if metrics is not None and hasattr(self.scheduler, 'step'):
            try:
                self.scheduler.step(metrics)
            except:
                self.scheduler.step()
        else:
            self.scheduler.step()


class CallbackList:
    """
    List of callbacks to be called during training.
    """
    
    def __init__(self, callbacks=None):
        """
        Initialize callback list.
        
        Args:
            callbacks: List of callbacks
        """
        self.callbacks = callbacks if callbacks else []
        
    def add(self, callback):
        """Add a callback."""
        self.callbacks.append(callback)
        
    def on_epoch_begin(self, epoch):
        """Call at beginning of epoch."""
        for callback in self.callbacks:
            if hasattr(callback, 'on_epoch_begin'):
                callback.on_epoch_begin(epoch)
                
    def on_epoch_end(self, epoch, logs=None):
        """Call at end of epoch."""
        for callback in self.callbacks:
            if hasattr(callback, 'on_epoch_end'):
                callback.on_epoch_end(epoch, logs)
                
    def on_batch_begin(self, batch):
        """Call at beginning of batch."""
        for callback in self.callbacks:
            if hasattr(callback, 'on_batch_begin'):
                callback.on_batch_begin(batch)
                
    def on_batch_end(self, batch, logs=None):
        """Call at end of batch."""
        for callback in self.callbacks:
            if hasattr(callback, 'on_batch_end'):
                callback.on_batch_end(batch, logs)
