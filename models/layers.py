"""Reusable custom layers
"""

import torch
import torch.nn as nn


class CustomDropout(nn.Module):
    """Custom Dropout layer.

    Implements inverted dropout so we don't have to scale at test time.
    During training: randomly zeros elements with probability p, then scales
    the remaining ones by 1/(1-p) to keep the expected value the same.
    During eval: just passes input through unchanged.
    """

    def __init__(self, p: float = 0.5):
        """
        Initialize the CustomDropout layer.

        Args:
            p: Dropout probability (probability of zeroing an element).
        """
        super(CustomDropout, self).__init__()

        # make sure the probability makes sense
        if p < 0.0 or p >= 1.0:
            raise ValueError(
                "Dropout probability has to be between 0 and 1, but got: " + str(p)
            )

        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the CustomDropout layer.

        Args:
            x: Input tensor for shape [B, C, H, W] or any shape.

        Returns:
            Output tensor with same shape as input.
        """
        # in eval mode, dropout is disabled - just return the input as is
        if not self.training:
            return x

        # probability of KEEPING a neuron active
        keep_prob = 1.0 - self.p

        # create a binary mask: bernoulli samples 1 with prob keep_prob, 0 otherwise
        # we make it the same shape, dtype and device as the input
        mask = torch.bernoulli(
            torch.full(x.shape, keep_prob, dtype=x.dtype, device=x.device)
        )

        # apply inverted dropout: multiply by mask, then scale up by 1/keep_prob
        # this scaling makes sure the expected value stays the same as without dropout
        output = (x * mask) / keep_prob

        return output
