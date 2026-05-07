"""
ResNet50 Backbone for Feature Extraction
Pretrained on ImageNet, adaptable for fine-tuning
"""

import torch
import torch.nn as nn
from torchvision import models


class ResNet50Backbone(nn.Module):
    """
    ResNet50 feature extractor (pretrained on ImageNet)

    Args:
        pretrained (bool): Use ImageNet pretrained weights
        freeze_early_layers (bool): Freeze first 3 ResNet blocks
        output_dim (int): Dimension of output features (default: 2048)
    """

    def __init__(self, pretrained=True, freeze_early_layers=True, output_dim=2048):
        super(ResNet50Backbone, self).__init__()

        # Load pretrained ResNet50
        resnet = models.resnet50(pretrained=pretrained)

        # Remove the final FC layer (we'll add custom heads)
        # ResNet50 ends with: avgpool -> fc
        # We want: conv layers -> avgpool -> our custom heads
        self.features = nn.Sequential(*list(resnet.children())[:-1])

        # Output dimension is 2048 for ResNet50
        self.output_dim = output_dim

        # Optionally freeze early layers for faster training
        if freeze_early_layers:
            self._freeze_early_layers()

    def _freeze_early_layers(self):
        """
        Freeze the entire backbone - only train task-specific heads.
        For small datasets (~5K samples), this prevents overfitting.
        """
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_layer4(self):
        """
        Unfreeze only layer4 for gradual fine-tuning (second training phase).
        Use with a lower learning rate (e.g., 1e-5).
        """
        modules = list(self.features.children())
        # layer4 is at index 7
        for param in modules[7].parameters():
            param.requires_grad = True

    def unfreeze_all(self):
        """Unfreeze all layers for full fine-tuning"""
        for param in self.parameters():
            param.requires_grad = True

    def forward(self, x):
        """
        Forward pass

        Args:
            x: Input images (B, 3, H, W)

        Returns:
            features: Flattened features (B, 2048)
        """
        # Extract features: (B, 3, H, W) -> (B, 2048, 1, 1)
        x = self.features(x)

        # Flatten: (B, 2048, 1, 1) -> (B, 2048)
        x = torch.flatten(x, 1)

        return x

    def get_num_trainable_params(self):
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_num_total_params(self):
        """Count total parameters"""
        return sum(p.numel() for p in self.parameters())


# Test the backbone
if __name__ == "__main__":
    print("Testing ResNet50 Backbone...")

    # Create model
    backbone = ResNet50Backbone(pretrained=True, freeze_early_layers=True)

    # Print info
    print(f"Output dimension: {backbone.output_dim}")
    print(f"Total parameters: {backbone.get_num_total_params():,}")
    print(f"Trainable parameters: {backbone.get_num_trainable_params():,}")

    # Test forward pass
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 268, 182)  # Movie poster size

    with torch.no_grad():
        features = backbone(dummy_input)

    print(f"\nInput shape: {dummy_input.shape}")
    print(f"Output features shape: {features.shape}")
    print(f"Expected: (batch_size={batch_size}, features=2048)")

    assert features.shape == (batch_size, 2048), "Output shape mismatch!"
    print("\n✅ Backbone test passed!")