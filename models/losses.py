"""
Multi-Task Loss Function
Combines Genre Classification (BCE) and Score Regression (SmoothL1/Huber) losses
"""

import torch
import torch.nn as nn


class MultiTaskLoss(nn.Module):
    """
    Weighted multi-task loss for genre classification + score regression

    Loss = w_genre * BCE(genre_pred, genre_true) + w_score * MSE(score_pred, score_true)

    Args:
        genre_weight (float): Weight for genre classification loss (default: 1.0)
        score_weight (float): Weight for score regression loss (default: 0.5)
        pos_weight (torch.Tensor, optional): Positive class weights for BCE (for class imbalance)
    """

    def __init__(self, genre_weight=1.0, score_weight=1.0, pos_weight=None):
        super(MultiTaskLoss, self).__init__()

        self.genre_weight = genre_weight
        self.score_weight = score_weight

        # Binary Cross Entropy for multi-label classification
        if pos_weight is not None:
            self.genre_criterion = nn.BCELoss(weight=pos_weight)
        else:
            self.genre_criterion = nn.BCELoss()

        # Smooth L1 (Huber) loss - more robust than MSE for regression
        self.score_criterion = nn.SmoothL1Loss()

    def forward(self, genre_pred, genre_true, score_pred, score_true):
        """
        Compute weighted multi-task loss

        Args:
            genre_pred: Predicted genre probabilities (B, num_genres) in [0, 1]
            genre_true: True genre labels (B, num_genres) in {0, 1}
            score_pred: Predicted scores (B, 1) - normalized
            score_true: True scores (B, 1) - normalized

        Returns:
            total_loss: Weighted sum of both losses
            genre_loss: Genre classification loss (for logging)
            score_loss: Score regression loss (for logging)
        """
        # Genre classification loss (BCE)
        genre_loss = self.genre_criterion(genre_pred, genre_true)

        # Score regression loss (MSE)
        score_loss = self.score_criterion(score_pred, score_true)

        # Weighted total loss
        total_loss = self.genre_weight * genre_loss + self.score_weight * score_loss

        return total_loss, genre_loss, score_loss

    def update_weights(self, genre_weight=None, score_weight=None):
        """
        Update loss weights during training (for dynamic weighting)

        Args:
            genre_weight: New genre loss weight
            score_weight: New score loss weight
        """
        if genre_weight is not None:
            self.genre_weight = genre_weight
        if score_weight is not None:
            self.score_weight = score_weight


# Test the loss function
if __name__ == "__main__":
    print("Testing Multi-Task Loss...")

    # Create loss function
    loss_fn = MultiTaskLoss(genre_weight=1.0, score_weight=0.5)

    # Create dummy predictions and targets
    batch_size = 4
    num_genres = 25

    # Simulated predictions
    genre_pred = torch.sigmoid(torch.randn(batch_size, num_genres))  # [0, 1]
    score_pred = torch.randn(batch_size, 1) * 0.5 + 0.5  # ~[0, 1]

    # Simulated ground truth
    genre_true = torch.randint(0, 2, (batch_size, num_genres)).float()  # {0, 1}
    score_true = torch.rand(batch_size, 1)  # [0, 1]

    # Compute loss
    total_loss, genre_loss, score_loss = loss_fn(
        genre_pred, genre_true, score_pred, score_true
    )

    print(f"Genre predictions shape: {genre_pred.shape}")
    print(f"Genre targets shape: {genre_true.shape}")
    print(f"Score predictions shape: {score_pred.shape}")
    print(f"Score targets shape: {score_true.shape}")

    print(f"\nLosses:")
    print(f"  Genre Loss (BCE): {genre_loss.item():.4f}")
    print(f"  Score Loss (MSE): {score_loss.item():.4f}")
    print(f"  Total Loss: {total_loss.item():.4f}")
    print(f"  Expected Total: {1.0 * genre_loss.item() + 0.5 * score_loss.item():.4f}")

    # Verify computation
    expected_total = loss_fn.genre_weight * genre_loss + loss_fn.score_weight * score_loss
    assert torch.isclose(total_loss, expected_total, rtol=1e-5), "Loss calculation error!"

    # Test weight update
    print("\nTesting weight update...")
    loss_fn.update_weights(genre_weight=0.8, score_weight=0.2)
    total_loss2, genre_loss2, score_loss2 = loss_fn(
        genre_pred, genre_true, score_pred, score_true
    )
    print(f"After weight update (0.8, 0.2):")
    print(f"  Total Loss: {total_loss2.item():.4f}")
    print(f"  Expected: {0.8 * genre_loss.item() + 0.2 * score_loss.item():.4f}")

    print("\n✅ Multi-task loss test passed!")