"""VGG11 encoder and full VGG11 model.

Architecture follows the official VGG11 paper (Configuration A):
https://arxiv.org/abs/1409.1556

Modifications from the original:
  - BatchNorm2d added after every Conv2d (before ReLU)
  - BatchNorm1d added after every Linear in the classifier head (before ReLU)
  - CustomDropout used instead of standard Dropout in the classifier head
  - Default num_classes=37 for Oxford-IIIT Pet instead of 1000
"""

from typing import Dict, Tuple, Union

import torch
import torch.nn as nn

from models.layers import CustomDropout


class VGG11Encoder(nn.Module):
    """VGG11-style encoder (convolutional backbone only).

    Takes an image [B, 3, 224, 224] and produces a bottleneck feature map
    [B, 512, 7, 7] after 5 convolutional blocks + max-pooling stages.

    When return_features=True, also returns intermediate feature maps
    (before each max-pool) for use as skip connections in U-Net decoding.
    """

    def __init__(self, in_channels: int = 3):
        """Initialize the VGG11Encoder model."""
        super(VGG11Encoder, self).__init__()

        # --- Block 1: 1 conv (3 -> 64 channels) + MaxPool ---
        # Input  : [B, 3,   224, 224]
        # After conv  : [B, 64, 224, 224]
        # After pool  : [B, 64, 112, 112]
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- Block 2: 1 conv (64 -> 128 channels) + MaxPool ---
        # After conv  : [B, 128, 112, 112]
        # After pool  : [B, 128, 56,  56 ]
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- Block 3: 2 convs (128 -> 256 channels) + MaxPool ---
        # After convs : [B, 256, 56, 56]
        # After pool  : [B, 256, 28, 28]
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- Block 4: 2 convs (256 -> 512 channels) + MaxPool ---
        # After convs : [B, 512, 28, 28]
        # After pool  : [B, 512, 14, 14]
        self.conv_block4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- Block 5: 2 convs (512 -> 512 channels) + MaxPool ---
        # After convs : [B, 512, 14, 14]
        # After pool  : [B, 512, 7,  7 ]  <- bottleneck
        self.conv_block5 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """Forward pass.

        Args:
            x: input image tensor [B, 3, H, W].
            return_features: if True, also return skip maps for U-Net decoder.

        Returns:
            - if return_features=False: bottleneck feature tensor [B, 512, 7, 7].
            - if return_features=True: (bottleneck, feature_dict) where feature_dict
              has keys "s1".."s5" pointing to pre-pool feature maps at each block.
        """
        # Block 1
        s1 = self.conv_block1(x)   # [B, 64, 224, 224] -- skip for U-Net
        x = self.pool1(s1)         # [B, 64, 112, 112]

        # Block 2
        s2 = self.conv_block2(x)   # [B, 128, 112, 112] -- skip for U-Net
        x = self.pool2(s2)         # [B, 128,  56,  56]

        # Block 3
        s3 = self.conv_block3(x)   # [B, 256, 56, 56] -- skip for U-Net
        x = self.pool3(s3)         # [B, 256, 28, 28]

        # Block 4
        s4 = self.conv_block4(x)   # [B, 512, 28, 28] -- skip for U-Net
        x = self.pool4(s4)         # [B, 512, 14, 14]

        # Block 5
        s5 = self.conv_block5(x)   # [B, 512, 14, 14] -- skip for U-Net
        bottleneck = self.pool5(s5) # [B, 512,  7,  7]

        if return_features:
            feature_dict = {
                "s1": s1,   # [B, 64,  224, 224]
                "s2": s2,   # [B, 128, 112, 112]
                "s3": s3,   # [B, 256,  56,  56]
                "s4": s4,   # [B, 512,  28,  28]
                "s5": s5,   # [B, 512,  14,  14]
            }
            return bottleneck, feature_dict

        return bottleneck


class VGG11(nn.Module):
    """Full VGG11 model = VGG11Encoder + Fully-Connected Classifier Head.

    Input image size is fixed at 224x224 as per the VGG11 paper.
    The FC head uses BatchNorm1d and CustomDropout for regularization.

    Design choices:
      - BatchNorm after every Conv (before ReLU): stabilizes gradients and lets
        us use higher learning rates. Placed before ReLU so normalization acts
        on the full pre-activation distribution.
      - CustomDropout after each of the first two FC layers: the FC layers have
        4096 neurons and are highly prone to co-adaptation. Dropout placed after
        BN+ReLU so normalization statistics are not disrupted by random masking.
    """

    def __init__(self, num_classes: int = 37, in_channels: int = 3, dropout_p: float = 0.5):
        """
        Initialize VGG11.

        Args:
            num_classes: number of output classes (37 for Oxford-IIIT Pet).
            in_channels: number of input image channels (3 for RGB).
            dropout_p: dropout probability for the FC layers.
        """
        super(VGG11, self).__init__()

        # Convolutional backbone (5 blocks, each ending with MaxPool)
        self.encoder = VGG11Encoder(in_channels=in_channels)

        # Fully-connected classifier head
        # After 5 MaxPool on a 224x224 image: 224 / 2^5 = 7
        # So bottleneck shape is [B, 512, 7, 7] -> flatten to [B, 25088]
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(4096, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(4096, num_classes),
        )

        # initialize weights properly
        self._initialize_weights()

    def _initialize_weights(self):
        """Kaiming init for conv layers, normal for linear layers."""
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
        """
        Forward pass.

        Args:
            x: input tensor [B, in_channels, 224, 224]

        Returns:
            logits [B, num_classes]
        """
        # pass through the encoder (convolutional blocks)
        features = self.encoder(x)                       # [B, 512, 7, 7]

        # flatten spatial dimensions
        x_flat = features.view(features.size(0), -1)     # [B, 25088]

        # pass through the fully connected head
        logits = self.classifier(x_flat)                 # [B, num_classes]

        return logits
