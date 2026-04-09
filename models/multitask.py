"""Unified multi-task model
"""

import os

import torch
import torch.nn as nn

from models.vgg11 import VGG11Encoder
from models.layers import CustomDropout


class MultiTaskPerceptionModel(nn.Module):
    """Shared-backbone multi-task model.

    One VGG11Encoder is shared across all three tasks.
    A single forward pass produces:
      - classification logits  [B, num_breeds]
      - localization bbox      [B, 4]  (x_center, y_center, width, height) in pixels
      - segmentation logits    [B, seg_classes, H, W]

    Weights are loaded from three pre-trained checkpoints:
      classifier.pth  -> encoder + classifier FC head
      localizer.pth   -> regression head
      unet.pth        -> U-Net decoder modules
    """

    def __init__(
        self,
        num_breeds: int = 37,
        seg_classes: int = 3,
        in_channels: int = 3,
        classifier_path: str = "checkpoints/classifier.pth",
        localizer_path: str = "checkpoints/localizer.pth",
        unet_path: str = "checkpoints/unet.pth",
    ):
        
        import gdown
        gdown.download(id="1tcErEp8Vlp5MGm6T6m2XB5BlY6gmiqsL", output=classifier_path, quiet=False)
        gdown.download(id="1Gb8b2ou6JUTvBnt86Ie2lHgpwuVwbKX5", output=localizer_path, quiet=False)
        gdown.download(id="181Tc7G3WrmgVmqyoht2xUyYxPZ3ajI0O", output=unet_path, quiet=False)
        """
        Initialize the shared backbone/heads using these trained weights.
        Args:
            num_breeds: Number of output classes for classification head.
            seg_classes: Number of output classes for segmentation head.
            in_channels: Number of input channels.
            classifier_path: Path to trained classifier weights.
            localizer_path: Path to trained localizer weights.
            unet_path: Path to trained unet weights.
        """
        super(MultiTaskPerceptionModel, self).__init__()

        # ---- Shared encoder (backbone) ----
        self.encoder = VGG11Encoder(in_channels=in_channels)

        # ---- Classification head ----
        # must match VGG11.classifier structure exactly for weight loading
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=0.5),
            nn.Linear(4096, num_breeds),
        )

        # ---- Localization head ----
        # must match VGG11Localizer.regression_head structure exactly
        self.regression_head = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=0.5),
            nn.Linear(4096, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            CustomDropout(p=0.5),
            nn.Linear(1024, 4),
        )

        # ---- Segmentation decoder ----
        # must match VGG11UNet decoder module names exactly for weight loading
        self.up1 = nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2)
        self.dec_block1 = nn.Sequential(
            nn.Conv2d(1024, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec_block2 = nn.Sequential(
            nn.Conv2d(768, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec_block3 = nn.Sequential(
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec_block4 = nn.Sequential(
            nn.Conv2d(192, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.up5 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec_block5 = nn.Sequential(
            nn.Conv2d(96, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.final_conv = nn.Conv2d(32, seg_classes, kernel_size=1)

        # load pre-trained weights from checkpoints
        self._load_checkpoints(classifier_path, localizer_path, unet_path)

    @staticmethod
    def _unwrap_state_dict(raw):
        # Checkpoints may be saved as plain state_dicts or wrapped as
        # {"state_dict": ..., "epoch": ..., "best_metric": ...} (see
        # checkpoints/checkpoints.md).  Unwrap either format.
        if isinstance(raw, dict) and "state_dict" in raw:
            return raw["state_dict"]
        return raw

    def _load_submodule(self, state_dict, prefix, module):
        """Extract keys that start with *prefix*, strip it, then load into *module*."""
        sub = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
        if sub:
            module.load_state_dict(sub)

    def _load_checkpoints(self, classifier_path, localizer_path, unet_path):
        """Load weights from trained model checkpoints into the right modules.

        Encoder design note
        -------------------
        During training (train.py) the encoder is *frozen* for both the
        localization and segmentation tasks.  All three checkpoints therefore
        share exactly the same encoder weights (the ones learned by the
        classifier).  Loading the encoder exclusively from classifier.pth is
        correct and consistent.
        """
        # ---- classifier.pth -> encoder + classifier head ----
        if os.path.exists(classifier_path):
            print("Loading classifier checkpoint: " + classifier_path)
            clf_state = self._unwrap_state_dict(
                torch.load(classifier_path, map_location="cpu")
            )
            self._load_submodule(clf_state, "encoder.",    self.encoder)
            self._load_submodule(clf_state, "classifier.", self.classifier)
        else:
            print("Warning: classifier checkpoint not found at " + classifier_path)

        # ---- localizer.pth -> regression head ----
        if os.path.exists(localizer_path):
            print("Loading localizer checkpoint: " + localizer_path)
            loc_state = self._unwrap_state_dict(
                torch.load(localizer_path, map_location="cpu")
            )
            self._load_submodule(loc_state, "regression_head.", self.regression_head)
        else:
            print("Warning: localizer checkpoint not found at " + localizer_path)

        # ---- unet.pth -> segmentation decoder modules ----
        if os.path.exists(unet_path):
            print("Loading UNet checkpoint: " + unet_path)
            unet_state = self._unwrap_state_dict(
                torch.load(unet_path, map_location="cpu")
            )
            for name in ["up1", "dec_block1", "up2", "dec_block2", "up3", "dec_block3",
                         "up4", "dec_block4", "up5", "dec_block5", "final_conv"]:
                self._load_submodule(unet_state, name + ".", getattr(self, name))
        else:
            print("Warning: UNet checkpoint not found at " + unet_path)

    def forward(self, x: torch.Tensor):
        """Forward pass for multi-task model.
        Args:
            x: Input tensor of shape [B, in_channels, H, W].
        Returns:
            A dict with keys:
            - 'classification': [B, num_breeds] logits tensor.
            - 'localization': [B, 4] bounding box tensor.
            - 'segmentation': [B, seg_classes, H, W] segmentation logits tensor
        """
        # single shared encoder forward (returns bottleneck + skip features)
        bottleneck, features = self.encoder(x, return_features=True)

        # flatten bottleneck for the FC-based heads
        x_flat = bottleneck.view(bottleneck.size(0), -1)  # [B, 25088]

        # ---- Classification ----
        cls_out = self.classifier(x_flat)        # [B, num_breeds]

        # ---- Localization ----
        loc_out = self.regression_head(x_flat)   # [B, 4]

        # ---- Segmentation decoder ----
        s1 = features["s1"]   # [B,  64, 224, 224]
        s2 = features["s2"]   # [B, 128, 112, 112]
        s3 = features["s3"]   # [B, 256,  56,  56]
        s4 = features["s4"]   # [B, 512,  28,  28]
        s5 = features["s5"]   # [B, 512,  14,  14]

        d = self.up1(bottleneck)
        d = torch.cat([d, s5], dim=1)
        d = self.dec_block1(d)

        d = self.up2(d)
        d = torch.cat([d, s4], dim=1)
        d = self.dec_block2(d)

        d = self.up3(d)
        d = torch.cat([d, s3], dim=1)
        d = self.dec_block3(d)

        d = self.up4(d)
        d = torch.cat([d, s2], dim=1)
        d = self.dec_block4(d)

        d = self.up5(d)
        d = torch.cat([d, s1], dim=1)
        d = self.dec_block5(d)

        seg_out = self.final_conv(d)             # [B, seg_classes, 224, 224]

        return {
            "classification": cls_out,
            "localization": loc_out,
            "segmentation": seg_out,
        }
