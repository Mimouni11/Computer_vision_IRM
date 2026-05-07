"""
Genre Classification Head
Multi-label classification for 23 movie genres
"""

import torch
import torch.nn as nn


class GenreHead(nn.Module):
    """
    Genre classification head for multi-label prediction

    Architecture:
        Input (2048) -> Linear -> ReLU -> Dropout -> Linear -> Sigmoid -> 23 classes

    Args:
        input_dim (int): Input feature dimension (from backbone)
        num_genres (int): Number of genre classes (default: 23)
        hidden_dim (int): Hidden layer dimension (default: 512)
        dropout (float): Dropout rate (default: 0.3)
    """

    def __init__(self, input_dim=2048, num_genres=23, hidden_dim=512, dropout=0.3):
        super(GenreHead, self).__init__()

        self.input_dim = input_dim
        self.num_genres = num_genres

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_genres),
            nn.Sigmoid()  # Multi-label: each genre is independent [0,1]
        )

    def forward(self, features):
        """
        Forward pass

        Args:
            features: Input features from backbone (B, input_dim)

        Returns:
            genre_probs: Genre probabilities (B, num_genres) in [0, 1]
        """
        return self.classifier(features)

    def predict(self, features, threshold=0.5):
        """
        Predict genres with threshold

        Args:
            features: Input features (B, input_dim)
            threshold: Probability threshold for positive class

        Returns:
            predictions: Binary predictions (B, num_genres) in {0, 1}
        """
        probs = self.forward(features)
        return (probs >= threshold).float()


# Test the genre head
if __name__ == "__main__":
    print("Testing Genre Classification Head...")

    # Create model
    genre_head = GenreHead(input_dim=2048, num_genres=23, hidden_dim=512)

    # Test forward pass
    batch_size = 4
    dummy_features = torch.randn(batch_size, 2048)

    with torch.no_grad():
        genre_probs = genre_head(dummy_features)
        genre_preds = genre_head.predict(dummy_features, threshold=0.5)

    print(f"Input features shape: {dummy_features.shape}")
    print(f"Output probabilities shape: {genre_probs.shape}")
    print(f"Output predictions shape: {genre_preds.shape}")

    # Check output ranges
    print(f"\nProbabilities range: [{genre_probs.min():.3f}, {genre_probs.max():.3f}]")
    print(f"Predictions unique values: {genre_preds.unique()}")

    # Check dimensions
    assert genre_probs.shape == (batch_size, 23), "Probability shape mismatch!"
    assert genre_preds.shape == (batch_size, 23), "Prediction shape mismatch!"
    assert torch.all((genre_probs >= 0) & (genre_probs <= 1)), "Probs not in [0,1]!"
    assert torch.all((genre_preds == 0) | (genre_preds == 1)), "Preds not binary!"

    print("\n✅ Genre head test passed!")