"""Localization modules
"""

import torch
import torch.nn as nn

from models.vgg11 import VGG11Encoder
from models.layers import CustomDropout


class VGG11Localizer(nn.Module):
    """VGG11-based object localizer.

    Uses the VGG11 convolutional backbone as a feature extractor, then
    attaches a regression head to predict bounding boxes.

    Output format: [x_center, y_center, width, height] in pixel coordinates.
    No activation on the final layer -- the MSE + IoU loss will push the
    network to output sensible positive values during training.
    """

    def __init__(self, in_channels: int = 3, dropout_p: float = 0.5):
        """
        Initialize the VGG11Localizer model.

        Args:
            in_channels: Number of input channels.
            dropout_p: Dropout probability for the localization head.
        """
        super(VGG11Localizer, self).__init__()

        # Shared convolutional backbone (same as classifier)
        self.encoder = VGG11Encoder(in_channels=in_channels)

        # Regression head: flatten bottleneck -> predict 4 bbox values
        # Using a smaller hidden size (1024) than the classifier to keep it lean
        self.regression_head = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(4096, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(1024, 4),   # x_center, y_center, width, height
        )

        # initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Kaiming init for conv, normal init for linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for localization model.
        Args:
            x: Input tensor of shape [B, in_channels, H, W].

        Returns:
            Bounding box coordinates [B, 4] in (x_center, y_center, width, height)
            format in original image pixel space (not normalized values).
        """
        # extract features with the VGG11 encoder
        features = self.encoder(x)                       # [B, 512, 7, 7]

        # flatten to a 1D feature vector per sample
        x_flat = features.view(features.size(0), -1)     # [B, 25088]

        # predict bounding box coordinates
        bbox = self.regression_head(x_flat)              # [B, 4]

        return bbox
