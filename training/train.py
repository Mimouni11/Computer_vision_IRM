"""
Main Training Script for Movie Poster Multi-Task Learning
Run this to train the model from scratch
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import os

# Import custom modules
from models.multi_task_model import MoviePosterMultiTaskModel
from models.losses import MultiTaskLoss
from trainer import MultiTaskTrainer
from dataset import MoviePosterDataset


def get_transforms(is_train=True, image_size=224):
    """
    Get data augmentation transforms

    Args:
        is_train: If True, apply training augmentations
        image_size: Target image size (default: 224 for ResNet)
    """
    if is_train:
        # Training: data augmentation
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet stats
                std=[0.229, 0.224, 0.225]
            )
        ])
    else:
        # Validation/Test: no augmentation
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    return transform


def main():
    # ========== CONFIGURATION ==========
    print("=" * 60)
    print("MOVIE POSTER MULTI-TASK LEARNING")
    print("=" * 60)

    # Paths
    TRAIN_CSV = "../data/processed/train.csv"
    VAL_CSV = "../data/processed/val.csv"
    CHECKPOINT_DIR = "checkpoints"

    # Hyperparameters
    CONFIG = {
        'num_genres': 25,
        'image_size': 224,
        'batch_size': 32,
        'num_epochs': 30,
        'learning_rate': 1e-4,
        'genre_weight': 1.0,
        'score_weight': 0.5,
        'num_workers': 4,
        'pretrained_backbone': True,
        'freeze_early_layers': True,
    }

    print("\nConfiguration:")
    for key, value in CONFIG.items():
        print(f"  {key}: {value}")
    print("=" * 60)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")

    # ========== DATA LOADING ==========
    print("\n" + "=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    # Transforms
    train_transform = get_transforms(is_train=True, image_size=CONFIG['image_size'])
    val_transform = get_transforms(is_train=False, image_size=CONFIG['image_size'])

    # Datasets
    train_dataset = MoviePosterDataset(
        csv_path=TRAIN_CSV,
        transform=train_transform,
        num_genres=CONFIG['num_genres']
    )

    val_dataset = MoviePosterDataset(
        csv_path=VAL_CSV,
        transform=val_transform,
        num_genres=CONFIG['num_genres']
    )

    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=CONFIG['num_workers'],
        pin_memory=True if torch.cuda.is_available() else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers'],
        pin_memory=True if torch.cuda.is_available() else False
    )

    print(f"\nTrain samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

    # ========== MODEL SETUP ==========
    print("\n" + "=" * 60)
    print("BUILDING MODEL")
    print("=" * 60)

    model = MoviePosterMultiTaskModel(
        num_genres=CONFIG['num_genres'],
        pretrained_backbone=CONFIG['pretrained_backbone'],
        freeze_early_layers=CONFIG['freeze_early_layers'],
        genre_hidden_dim=512,
        score_hidden_dim=256,
        genre_dropout=0.3,
        score_dropout=0.2
    )

    # Print model info
    params = model.get_num_params()
    print(f"\nModel Parameters:")
    print(f"  Total: {params['total']:,}")
    print(f"  Trainable: {params['trainable']:,}")
    print(f"  Backbone (trainable): {params['backbone_trainable']:,}")
    print(f"  Genre Head: {params['genre_head']:,}")
    print(f"  Score Head: {params['score_head']:,}")

    # ========== TRAINING SETUP ==========
    print("\n" + "=" * 60)
    print("TRAINING SETUP")
    print("=" * 60)

    # Loss function
    criterion = MultiTaskLoss(
        genre_weight=CONFIG['genre_weight'],
        score_weight=CONFIG['score_weight']
    )

    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=CONFIG['learning_rate']
    )

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=3
    )

    print(f"\nOptimizer: Adam")
    print(f"Learning Rate: {CONFIG['learning_rate']}")
    print(f"Scheduler: ReduceLROnPlateau (factor=0.5, patience=3)")
    print(f"Loss Weights: Genre={CONFIG['genre_weight']}, Score={CONFIG['score_weight']}")

    # ========== TRAINER ==========
    print("\n" + "=" * 60)
    print("INITIALIZING TRAINER")
    print("=" * 60)

    trainer = MultiTaskTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        scheduler=scheduler,
        checkpoint_dir=CHECKPOINT_DIR,
        log_interval=10
    )

    # ========== TRAINING ==========
    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)
    print(f"Epochs: {CONFIG['num_epochs']}")
    print(f"Checkpoint directory: {CHECKPOINT_DIR}")
    print("=" * 60 + "\n")

    # Train the model
    history = trainer.train(num_epochs=CONFIG['num_epochs'])

    # ========== TRAINING COMPLETE ==========
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"Best model saved to: {CHECKPOINT_DIR}/best_model.pth")
    print(f"Best validation loss: {trainer.best_val_loss:.4f}")
    print(f"Best epoch: {trainer.best_epoch}")

    # Save final training history
    import json
    history_path = os.path.join(CHECKPOINT_DIR, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to: {history_path}")

    print("\n" + "=" * 60)
    print("✅ ALL DONE! Model ready for evaluation.")
    print("=" * 60)


if __name__ == "__main__":
    main()