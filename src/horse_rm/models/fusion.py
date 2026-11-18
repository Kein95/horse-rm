"""Attention-based multi-frame fusion over 2D feature maps.

For multi-frame inputs (e.g. a short track of the same plate), a per-pixel score
network weights each frame's feature map and sums them. For single-frame inputs,
set ``num_frames=1`` and the module reduces to a weighted identity.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import NUM_FRAMES


class AttentionFusion(nn.Module):
    def __init__(self, channels, num_frames=NUM_FRAMES):
        super().__init__()
        self.num_frames = num_frames
        self.score_net = nn.Sequential(
            nn.Conv2d(channels, channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, 1, 1),
        )

    def forward(self, x):
        """x: [B*num_frames, C, H, W] -> [B, C, H, W]."""
        total, c, h, w = x.size()
        num_frames = self.num_frames
        batch_size = total // num_frames
        x_view = x.view(batch_size, num_frames, c, h, w)
        scores = self.score_net(x).view(batch_size, num_frames, 1, h, w)
        weights = F.softmax(scores, dim=1)
        return torch.sum(x_view * weights, dim=1)
