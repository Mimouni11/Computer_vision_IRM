"""
Trainer for Multi-Task Movie Poster Model
Handles training loop, validation, checkpointing, and logging
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import time
from pathlib import Path


class MultiTaskTrainer:
    """
    Trainer for multi-task learning (genre classification + score regression)

    Args:
        model: Multi-task model
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Multi-task loss function
        optimizer: Optimizer (e.g., Adam)
        device: Device to train on (cuda/cpu)
        scheduler: Optional learning rate scheduler
        checkpoint_dir: Directory to save checkpoints
        log_interval: Print metrics every N batches
    """

    def __init__(
            self,
            model,
            train_loader,
            val_loader,
            criterion,
            optimizer,
            device='cuda',
            scheduler=None,
            checkpoint_dir='checkpoints',
            log_interval=10
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.scheduler = scheduler
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_interval = log_interval

        # Create checkpoint directory
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Training history
        self.history = {
            'train_loss': [],
            'train_genre_loss': [],
            'train_score_loss': [],
            'val_loss': [],
            'val_genre_loss': [],
            'val_score_loss': [],
            'learning_rates': []
        }

        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_epoch = 0

    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()

        total_loss = 0
        total_genre_loss = 0
        total_score_loss = 0
        num_batches = len(self.train_loader)

        # Progress bar
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch} [Train]')

        for batch_idx, (images, genres, scores) in enumerate(pbar):
            # Move to device
            images = images.to(self.device)
            genres = genres.to(self.device)
            scores = scores.to(self.device)

            # Forward pass
            genre_pred, score_pred = self.model(images)

            # Compute loss
            loss, genre_loss, score_loss = self.criterion(
                genre_pred, genres, score_pred, scores
            )

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Accumulate losses
            total_loss += loss.item()
            total_genre_loss += genre_loss.item()
            total_score_loss += score_loss.item()

            # Update progress bar
            if (batch_idx + 1) % self.log_interval == 0:
                avg_loss = total_loss / (batch_idx + 1)
                pbar.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'genre': f'{total_genre_loss / (batch_idx + 1):.4f}',
                    'score': f'{total_score_loss / (batch_idx + 1):.4f}'
                })

        # Epoch averages
        avg_loss = total_loss / num_batches
        avg_genre_loss = total_genre_loss / num_batches
        avg_score_loss = total_score_loss / num_batches

        return avg_loss, avg_genre_loss, avg_score_loss

    @torch.no_grad()
    def validate(self, epoch):
        """Validate the model"""
        self.model.eval()

        total_loss = 0
        total_genre_loss = 0
        total_score_loss = 0
        num_batches = len(self.val_loader)

        pbar = tqdm(self.val_loader, desc=f'Epoch {epoch} [Val]')

        for images, genres, scores in pbar:
            # Move to device
            images = images.to(self.device)
            genres = genres.to(self.device)
            scores = scores.to(self.device)

            # Forward pass
            genre_pred, score_pred = self.model(images)

            # Compute loss
            loss, genre_loss, score_loss = self.criterion(
                genre_pred, genres, score_pred, scores
            )

            # Accumulate losses
            total_loss += loss.item()
            total_genre_loss += genre_loss.item()
            total_score_loss += score_loss.item()

            pbar.set_postfix({
                'loss': f'{total_loss / (pbar.n + 1):.4f}'
            })

        # Epoch averages
        avg_loss = total_loss / num_batches
        avg_genre_loss = total_genre_loss / num_batches
        avg_score_loss = total_score_loss / num_batches

        return avg_loss, avg_genre_loss, avg_score_loss

    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        # Save latest checkpoint
        path = self.checkpoint_dir / 'latest_checkpoint.pth'
        torch.save(checkpoint, path)

        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f'✅ Best model saved! (Val Loss: {self.best_val_loss:.4f})')

    def load_checkpoint(self, checkpoint_path):
        """Load model from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.history = checkpoint.get('history', self.history)

        start_epoch = checkpoint['epoch'] + 1
        print(f'✅ Checkpoint loaded from epoch {checkpoint["epoch"]}')

        return start_epoch

    def train(self, num_epochs, resume_from=None):
        """
        Full training loop

        Args:
            num_epochs: Number of epochs to train
            resume_from: Path to checkpoint to resume from (optional)
        """
        start_epoch = 1

        # Resume from checkpoint if provided
        if resume_from is not None and os.path.exists(resume_from):
            start_epoch = self.load_checkpoint(resume_from)

        print("=" * 60)
        print("STARTING TRAINING")
        print("=" * 60)
        print(f"Device: {self.device}")
        print(f"Epochs: {start_epoch} - {num_epochs}")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
        print("=" * 60)

        for epoch in range(start_epoch, num_epochs + 1):
            epoch_start = time.time()

            # Train
            train_loss, train_genre_loss, train_score_loss = self.train_epoch(epoch)

            # Validate
            val_loss, val_genre_loss, val_score_loss = self.validate(epoch)

            # Update learning rate
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']

            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_genre_loss'].append(train_genre_loss)
            self.history['train_score_loss'].append(train_score_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_genre_loss'].append(val_genre_loss)
            self.history['val_score_loss'].append(val_score_loss)
            self.history['learning_rates'].append(current_lr)

            # Check if best model
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.best_epoch = epoch

            # Save checkpoint
            self.save_checkpoint(epoch, is_best=is_best)

            # Print epoch summary
            epoch_time = time.time() - epoch_start
            print(f"\n{'=' * 60}")
            print(f"EPOCH {epoch}/{num_epochs} - Time: {epoch_time:.1f}s")
            print(f"{'=' * 60}")
            print(f"Train Loss: {train_loss:.4f} (Genre: {train_genre_loss:.4f}, Score: {train_score_loss:.4f})")
            print(f"Val Loss:   {val_loss:.4f} (Genre: {val_genre_loss:.4f}, Score: {val_score_loss:.4f})")
            print(f"LR: {current_lr:.6f}")
            print(f"Best Val Loss: {self.best_val_loss:.4f} (Epoch {self.best_epoch})")
            print(f"{'=' * 60}\n")

        print("=" * 60)
        print("✅ TRAINING COMPLETE!")
        print("=" * 60)
        print(f"Best model at epoch {self.best_epoch}")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print(f"Model saved to: {self.checkpoint_dir / 'best_model.pth'}")
        print("=" * 60)

        return self.history


# Quick test
if __name__ == "__main__":
    print("Trainer module loaded successfully!")
    print("Use this module with your model and data loaders.")