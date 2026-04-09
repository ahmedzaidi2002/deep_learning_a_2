"""Segmentation model
"""

import torch
import torch.nn as nn

from models.vgg11 import VGG11Encoder
from models.layers import CustomDropout


class VGG11UNet(nn.Module):
    """U-Net style segmentation network using VGG11 as the encoder.

    Architecture:
      Encoder  (contracting path): VGG11 convolutional backbone
                                   5 blocks, each ending with MaxPool 2x2
      Decoder  (expansive path):   5 symmetric upsampling stages
                                   each uses ConvTranspose2d (NOT bilinear)
                                   followed by concatenation of the matching
                                   encoder skip feature and a conv block.

    Skip connections bridge encoder block outputs (before MaxPool) to the
    corresponding decoder stages, preserving spatial detail.

    Channel counts at each decoder stage:
      up1:  bottleneck 512 -> 512,  cat s5  512 -> 1024, out 512
      up2:  512 -> 256,             cat s4  512 ->  768, out 256
      up3:  256 -> 128,             cat s3  256 ->  384, out 128
      up4:  128 ->  64,             cat s2  128 ->  192, out  64
      up5:   64 ->  32,             cat s1   64 ->   96, out  32
      final_conv: 32 -> num_classes (1x1)
    """

    def __init__(self, num_classes: int = 3, in_channels: int = 3, dropout_p: float = 0.5):
        """
        Initialize the VGG11UNet model.

        Args:
            num_classes: Number of output classes (3 for trimap: fg/bg/boundary).
            in_channels: Number of input channels.
            dropout_p: Dropout probability (reserved for future use in head).
        """
        super(VGG11UNet, self).__init__()

        # Encoder: VGG11 backbone with skip feature support
        self.encoder = VGG11Encoder(in_channels=in_channels)

        # ---- Decoder Block 1 ----
        # Upsample bottleneck: [B, 512, 7, 7] -> [B, 512, 14, 14]
        # Concat with s5      : [B, 512, 14,14] -> [B, 1024, 14, 14]
        # Conv block          : [B, 1024, 14,14] -> [B, 512, 14, 14]
        self.up1 = nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2)
        self.dec_block1 = nn.Sequential(
            nn.Conv2d(1024, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        # ---- Decoder Block 2 ----
        # Upsample: [B, 512, 14,14] -> [B, 256, 28, 28]
        # Concat s4: 256+512 = 768 channels
        # Conv block: -> [B, 256, 28, 28]
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec_block2 = nn.Sequential(
            nn.Conv2d(768, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        # ---- Decoder Block 3 ----
        # Upsample: [B, 256, 28,28] -> [B, 128, 56, 56]
        # Concat s3: 128+256 = 384 channels
        # Conv block: -> [B, 128, 56, 56]
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec_block3 = nn.Sequential(
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        # ---- Decoder Block 4 ----
        # Upsample: [B, 128, 56,56] -> [B, 64, 112, 112]
        # Concat s2: 64+128 = 192 channels
        # Conv block: -> [B, 64, 112, 112]
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec_block4 = nn.Sequential(
            nn.Conv2d(192, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # ---- Decoder Block 5 ----
        # Upsample: [B, 64, 112,112] -> [B, 32, 224, 224]
        # Concat s1: 32+64 = 96 channels
        # Conv block: -> [B, 32, 224, 224]
        self.up5 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec_block5 = nn.Sequential(
            nn.Conv2d(96, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # Final 1x1 conv: map 32 channels to num_classes
        self.final_conv = nn.Conv2d(32, num_classes, kernel_size=1)

        # initialize decoder weights (encoder is initialized inside VGG11Encoder)
        self._initialize_weights()

    def _initialize_weights(self):
        """Kaiming init for conv/deconv layers in the decoder."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for segmentation model.
        Args:
            x: Input tensor of shape [B, in_channels, H, W].

        Returns:
            Segmentation logits [B, num_classes, H, W].
        """
        # ---- Encoder (with skip features) ----
        bottleneck, features = self.encoder(x, return_features=True)

        s1 = features["s1"]   # [B,  64, 224, 224]
        s2 = features["s2"]   # [B, 128, 112, 112]
        s3 = features["s3"]   # [B, 256,  56,  56]
        s4 = features["s4"]   # [B, 512,  28,  28]
        s5 = features["s5"]   # [B, 512,  14,  14]

        # ---- Decoder ----

        # Stage 1: upsample bottleneck, fuse with s5
        d = self.up1(bottleneck)        # [B, 512, 14, 14]
        d = torch.cat([d, s5], dim=1)   # [B, 1024, 14, 14]
        d = self.dec_block1(d)          # [B, 512, 14, 14]

        # Stage 2: upsample, fuse with s4
        d = self.up2(d)                 # [B, 256, 28, 28]
        d = torch.cat([d, s4], dim=1)   # [B, 768, 28, 28]
        d = self.dec_block2(d)          # [B, 256, 28, 28]

        # Stage 3: upsample, fuse with s3
        d = self.up3(d)                 # [B, 128, 56, 56]
        d = torch.cat([d, s3], dim=1)   # [B, 384, 56, 56]
        d = self.dec_block3(d)          # [B, 128, 56, 56]

        # Stage 4: upsample, fuse with s2
        d = self.up4(d)                 # [B, 64, 112, 112]
        d = torch.cat([d, s2], dim=1)   # [B, 192, 112, 112]
        d = self.dec_block4(d)          # [B, 64, 112, 112]

        # Stage 5: upsample, fuse with s1 (back to full resolution)
        d = self.up5(d)                 # [B, 32, 224, 224]
        d = torch.cat([d, s1], dim=1)   # [B, 96, 224, 224]
        d = self.dec_block5(d)          # [B, 32, 224, 224]

        # Final prediction
        out = self.final_conv(d)        # [B, num_classes, 224, 224]

        return out
