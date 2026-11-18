"""Spatial Transformer Network - a lightweight affine rectifier.

Predicts a 2x3 affine matrix from the input and is applied before encoding so the
plate is geometrically normalized. Initialized to the identity transform.
"""
import torch
import torch.nn as nn


class STNBlock(nn.Module):
    """Affine localization network. Operates on the RGB stream (3-channel input)."""

    def __init__(self, in_channels=3):
        super().__init__()
        self.localization = nn.Sequential(
            nn.Conv2d(in_channels, 32, 5, 2, 2),
            nn.MaxPool2d(2, 2),
            nn.ReLU(True),
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.ReLU(True),
            nn.AdaptiveAvgPool2d((4, 8)),
        )
        self.fc_loc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 8, 128),
            nn.ReLU(True),
            nn.Linear(128, 6),
        )
        # Initialize to identity affine so STN starts as a no-op.
        self.fc_loc[-1].weight.data.zero_()
        self.fc_loc[-1].bias.data.copy_(
            torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float)
        )

    def forward(self, x):
        xs = self.localization(x)
        theta = self.fc_loc(xs).view(-1, 2, 3)
        return theta
