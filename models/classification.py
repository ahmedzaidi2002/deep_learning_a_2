"""Classification components
"""

import torch
import torch.nn as nn

from models.vgg11 import VGG11


class VGG11Classifier(nn.Module):
    """Full classifier = VGG11Encoder + ClassificationHead.

    Thin wrapper around the VGG11 model for the classification task.
    """

    def __init__(self, num_classes: int = 37, in_channels: int = 3, dropout_p: float = 0.5):
        """
        Initialize the VGG11Classifier model.
        Args:
            num_classes: Number of output classes.
            in_channels: Number of input channels.
            dropout_p: Dropout probability for the classifier head.
        """
        super(VGG11Classifier, self).__init__()

        # use the full VGG11 model internally
        self.model = VGG11(
            num_classes=num_classes,
            in_channels=in_channels,
            dropout_p=dropout_p,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for classification model.
        Args:
            x: Input tensor of shape [B, in_channels, H, W].
        Returns:
            Classification logits [B, num_classes].
        """
        return self.model(x)
