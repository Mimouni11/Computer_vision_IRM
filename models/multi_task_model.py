"""
Multi-Task Model for Movie Poster Analysis
Combines ResNet50 backbone with genre classification and score regression heads
"""

import torch
import torch.nn as nn
from models.backbone import ResNet50Backbone
from models.genre_head import GenreHead
from models.score_head import ScoreHead


class MoviePosterMultiTaskModel(nn.Module):
    """
    Complete multi-task model for movie poster analysis

    Architecture:
        Input Image (3, H, W)
            ↓
        ResNet50 Backbone → Features (2048)
            ↓              ↓
        Genre Head      Score Head
            ↓              ↓
        Genres (25)    Score (1)

    Args:
        num_genres (int): Number of genre classes (default: 25)
        pretrained_backbone (bool): Use ImageNet pretrained ResNet50
        freeze_early_layers (bool): Freeze early ResNet layers
        genre_hidden_dim (int): Hidden dimension for genre head
        score_hidden_dim (int): Hidden dimension for score head
        genre_dropout (float): Dropout for genre head
        score_dropout (float): Dropout for score head
    """

    def __init__(
            self,
            num_genres=25,
            pretrained_backbone=True,
            freeze_early_layers=True,
            genre_hidden_dim=512,
            score_hidden_dim=256,
            genre_dropout=0.3,
            score_dropout=0.2
    ):
        super(MoviePosterMultiTaskModel, self).__init__()

        self.num_genres = num_genres

        # Shared backbone
        self.backbone = ResNet50Backbone(
            pretrained=pretrained_backbone,
            freeze_early_layers=freeze_early_layers
        )

        # Task-specific heads
        self.genre_head = GenreHead(
            input_dim=self.backbone.output_dim,
            num_genres=num_genres,
            hidden_dim=genre_hidden_dim,
            dropout=genre_dropout
        )

        self.score_head = ScoreHead(
            input_dim=self.backbone.output_dim,
            hidden_dim=score_hidden_dim,
            dropout=score_dropout
        )

    def forward(self, images):
        """
        Forward pass

        Args:
            images: Input movie posters (B, 3, H, W)

        Returns:
            genre_probs: Genre probabilities (B, num_genres)
            score_pred: IMDB score predictions (B, 1)
        """
        # Extract features from backbone
        features = self.backbone(images)

        # Get predictions from both heads
        genre_probs = self.genre_head(features)
        score_pred = self.score_head(features)

        return genre_probs, score_pred

    def predict(self, images, genre_threshold=0.5, score_range=(0.0, 1.0)):
        """
        Make predictions with post-processing

        Args:
            images: Input movie posters (B, 3, H, W)
            genre_threshold: Threshold for genre classification
            score_range: (min, max) range for score clamping

        Returns:
            genre_preds: Binary genre predictions (B, num_genres)
            score_preds: Clamped score predictions (B, 1)
        """
        genre_probs, score_pred = self.forward(images)

        # Threshold genres
        genre_preds = (genre_probs >= genre_threshold).float()

        # Clamp scores
        score_preds = torch.clamp(score_pred, score_range[0], score_range[1])

        return genre_preds, score_preds

    def unfreeze_backbone(self):
        """Unfreeze all backbone layers for full fine-tuning"""
        self.backbone.unfreeze_all()

    def unfreeze_layer4(self):
        """Unfreeze only layer4 for gradual fine-tuning (phase 2)"""
        self.backbone.unfreeze_layer4()

    def get_num_params(self):
        """Get parameter counts"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)

        backbone_total = sum(p.numel() for p in self.backbone.parameters())
        backbone_trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)

        genre_params = sum(p.numel() for p in self.genre_head.parameters())
        score_params = sum(p.numel() for p in self.score_head.parameters())

        return {
            'total': total,
            'trainable': trainable,
            'backbone_total': backbone_total,
            'backbone_trainable': backbone_trainable,
            'genre_head': genre_params,
            'score_head': score_params
        }


# Test the complete model
if __name__ == "__main__":
    print("Testing Complete Multi-Task Model...")
    print("=" * 60)

    # Create model
    model = MoviePosterMultiTaskModel(
        num_genres=23,
        pretrained_backbone=True,
        freeze_early_layers=True,
        genre_hidden_dim=512,
        score_hidden_dim=256
    )

    # Print parameter counts
    params = model.get_num_params()
    print(f"\nModel Parameters:")
    print(f"  Total: {params['total']:,}")
    print(f"  Trainable: {params['trainable']:,}")
    print(f"  Backbone (total): {params['backbone_total']:,}")
    print(f"  Backbone (trainable): {params['backbone_trainable']:,}")
    print(f"  Genre Head: {params['genre_head']:,}")
    print(f"  Score Head: {params['score_head']:,}")

    # Test forward pass
    print("\n" + "=" * 60)
    print("Testing forward pass...")

    batch_size = 4
    dummy_images = torch.randn(batch_size, 3, 268, 182)

    with torch.no_grad():
        genre_probs, score_pred = model(dummy_images)
        genre_preds_binary, score_pred_clamped = model.predict(
            dummy_images,
            genre_threshold=0.5,
            score_range=(0.0, 1.0)
        )

    print(f"\nInput shape: {dummy_images.shape}")
    print(f"Genre probabilities shape: {genre_probs.shape}")
    print(f"Genre predictions shape: {genre_preds_binary.shape}")
    print(f"Score predictions shape: {score_pred.shape}")

    print(f"\nGenre probs range: [{genre_probs.min():.3f}, {genre_probs.max():.3f}]")
    print(f"Score preds range: [{score_pred.min():.3f}, {score_pred.max():.3f}]")
    print(f"Score clamped range: [{score_pred_clamped.min():.3f}, {score_pred_clamped.max():.3f}]")

    # Verify shapes
    assert genre_probs.shape == (batch_size, 25), "Genre output shape mismatch!"
    assert score_pred.shape == (batch_size, 1), "Score output shape mismatch!"

    # Test denormalization
    print("\n" + "=" * 60)
    print("Testing score denormalization...")

    imdb_scores = model.score_head.denormalize(score_pred_clamped, min_imdb=1.0, max_imdb=10.0)
    print(f"IMDB scores (1-10 scale): {imdb_scores.squeeze()}")
    print(f"IMDB range: [{imdb_scores.min():.2f}, {imdb_scores.max():.2f}]")

    assert torch.all((imdb_scores >= 1) & (imdb_scores <= 10)), "IMDB scores out of range!"

    print("\n" + "=" * 60)
    print("✅ All tests passed!")
    print("=" * 60)
    print("\nModel ready for training! 🚀")