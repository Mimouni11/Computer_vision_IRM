"""
IMDB Score Regression Head
Predicts normalized IMDB score (0-1 range)
"""

import torch
import torch.nn as nn


class ScoreHead(nn.Module):
    """
    IMDB score regression head

    Architecture:
        Input (2048) -> Linear -> ReLU -> Dropout -> Linear -> 1 value

    Args:
        input_dim (int): Input feature dimension (from backbone)
        hidden_dim (int): Hidden layer dimension (default: 256)
        dropout (float): Dropout rate (default: 0.2)
    """

    def __init__(self, input_dim=2048, hidden_dim=256, dropout=0.2):
        super(ScoreHead, self).__init__()

        self.input_dim = input_dim

        # Regression head
        self.regressor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)  # Single continuous value
        )

    def forward(self, features):
        """
        Forward pass

        Args:
            features: Input features from backbone (B, input_dim)

        Returns:
            scores: Predicted IMDB scores (B, 1) - raw outputs
        """
        return self.regressor(features)

    def predict(self, features, min_score=0.0, max_score=1.0):
        """
        Predict scores with clamping to valid range

        Args:
            features: Input features (B, input_dim)
            min_score: Minimum valid score (default: 0.0 for normalized)
            max_score: Maximum valid score (default: 1.0 for normalized)

        Returns:
            scores: Clamped predictions (B, 1)
        """
        scores = self.forward(features)
        return torch.clamp(scores, min_score, max_score)

    def denormalize(self, normalized_scores, min_imdb=1.0, max_imdb=10.0):
        """
        Convert normalized scores (0-1) back to IMDB scale (1-10)

        Args:
            normalized_scores: Scores in [0, 1] range
            min_imdb: Minimum IMDB score (default: 1.0)
            max_imdb: Maximum IMDB score (default: 10.0)

        Returns:
            imdb_scores: Scores in [min_imdb, max_imdb] range
        """
        return normalized_scores * (max_imdb - min_imdb) + min_imdb


# Test the score head
if __name__ == "__main__":
    print("Testing IMDB Score Regression Head...")

    # Create model
    score_head = ScoreHead(input_dim=2048, hidden_dim=256)

    # Test forward pass
    batch_size = 4
    dummy_features = torch.randn(batch_size, 2048)

    with torch.no_grad():
        scores_raw = score_head(dummy_features)
        scores_clamped = score_head.predict(dummy_features, min_score=0.0, max_score=1.0)
        scores_imdb = score_head.denormalize(scores_clamped, min_imdb=1.0, max_imdb=10.0)

    print(f"Input features shape: {dummy_features.shape}")
    print(f"Raw scores shape: {scores_raw.shape}")
    print(f"Clamped scores shape: {scores_clamped.shape}")
    print(f"IMDB scores shape: {scores_imdb.shape}")

    # Check ranges
    print(f"\nRaw scores range: [{scores_raw.min():.3f}, {scores_raw.max():.3f}]")
    print(f"Clamped (0-1) range: [{scores_clamped.min():.3f}, {scores_clamped.max():.3f}]")
    print(f"IMDB (1-10) range: [{scores_imdb.min():.3f}, {scores_imdb.max():.3f}]")

    # Check dimensions
    assert scores_raw.shape == (batch_size, 1), "Raw score shape mismatch!"
    assert scores_clamped.shape == (batch_size, 1), "Clamped score shape mismatch!"
    assert torch.all((scores_clamped >= 0) & (scores_clamped <= 1)), "Clamped not in [0,1]!"
    assert torch.all((scores_imdb >= 1) & (scores_imdb <= 10)), "IMDB not in [1,10]!"

    print("\n✅ Score head test passed!")