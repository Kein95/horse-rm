"""Structural (edge) prior: a Canny ground-truth detector + an edge imaginator.

The imaginator is a small CNN (~94K params) that predicts a clean binary edge map
from the (possibly degraded) low-resolution RGB input. During training the target
is a Canny map computed from the high-resolution reference; at inference only the
imagined edge is used and concatenated to the RGB stream as a 4th channel.

``CannyEdgeDetector`` is a pure-PyTorch Canny (Gaussian -> Sobel -> non-maximum
suppression -> double threshold -> hysteresis), used only for ground-truth edge
generation inside ``torch.no_grad`` so its non-differentiable steps are safe.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CannyEdgeDetector(nn.Module):
    """Binary {0,1} Canny edge map per sample, computed on-device."""

    def __init__(self, low_threshold=0.10, high_threshold=0.20,
                 gaussian_kernel_size=5, gaussian_sigma=1.0):
        super().__init__()
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.gaussian_kernel_size = gaussian_kernel_size
        coords = torch.arange(gaussian_kernel_size).float() - (gaussian_kernel_size - 1) / 2.0
        g1 = torch.exp(-(coords ** 2) / (2.0 * gaussian_sigma ** 2))
        g1 = g1 / g1.sum()
        g2 = (g1[:, None] * g1[None, :]).view(1, 1, gaussian_kernel_size, gaussian_kernel_size)
        self.register_buffer('gaussian', g2)
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))

    def forward(self, x):
        # 1) Grayscale (luminance)
        gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        # 2) Gaussian blur (denoise)
        pad_g = self.gaussian_kernel_size // 2
        blurred = F.conv2d(gray, self.gaussian, padding=pad_g)
        # 3) Sobel gradients
        gx = F.conv2d(blurred, self.sobel_x, padding=1)
        gy = F.conv2d(blurred, self.sobel_y, padding=1)
        magnitude = torch.sqrt(gx * gx + gy * gy + 1e-8)
        # Per-sample max-normalize. A percentile+clamp variant was tried and reverted:
        # clamping creates saturation plateaus where every pixel == 1.0, and strict
        # ">" NMS then suppresses all of them, yielding 0 edges for sharp inputs.
        B = magnitude.size(0)
        max_vals = magnitude.view(B, -1).max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        mag = magnitude / (max_vals + 1e-8)
        # 4) Direction quantization to {0, 45, 90, 135}
        angle_deg = (torch.atan2(gy, gx) * (180.0 / 3.141592653589793)) % 180.0
        # 5) Non-maximum suppression (vectorized, 4 directional neighbor pairs)
        H, W = mag.shape[-2:]
        mp = F.pad(mag, (1, 1, 1, 1), mode='replicate')
        n_l  = mp[..., 1:H+1, 0:W]
        n_r  = mp[..., 1:H+1, 2:W+2]
        n_t  = mp[..., 0:H,   1:W+1]
        n_b  = mp[..., 2:H+2, 1:W+1]
        n_tl = mp[..., 0:H,   0:W]
        n_tr = mp[..., 0:H,   2:W+2]
        n_bl = mp[..., 2:H+2, 0:W]
        n_br = mp[..., 2:H+2, 2:W+2]
        d0   = (angle_deg < 22.5) | (angle_deg >= 157.5)
        d45  = (angle_deg >= 22.5) & (angle_deg < 67.5)
        d90  = (angle_deg >= 67.5) & (angle_deg < 112.5)
        d135 = (angle_deg >= 112.5) & (angle_deg < 157.5)
        keep = torch.zeros_like(mag, dtype=torch.bool)
        keep = keep | (d0   & (mag >= n_l)  & (mag >= n_r))
        keep = keep | (d45  & (mag >= n_tr) & (mag >= n_bl))
        keep = keep | (d90  & (mag >= n_t)  & (mag >= n_b))
        keep = keep | (d135 & (mag >= n_tl) & (mag >= n_br))
        nms = mag * keep.float()
        # 6) Double threshold
        strong = (nms >= self.high_threshold).float()
        weak = ((nms >= self.low_threshold) & (nms < self.high_threshold)).float()
        # 7) Hysteresis: dilate strong edges into adjacent weak pixels until
        #    convergence (paper-faithful Canny). Capped at H iters (longest weak chain).
        edges = strong
        for _ in range(H):
            dil = F.max_pool2d(edges, kernel_size=3, stride=1, padding=1)
            new_edges = torch.maximum(edges, dil * weak)
            if torch.equal(new_edges, edges):
                break
            edges = new_edges
        return edges


class StructureImaginator(nn.Module):
    """Imagines a clean edge map from a blurry/low-res RGB input (~94K params)."""

    def __init__(self, in_channels=3, hidden_channels=64):
        super().__init__()
        self.edge_detector = CannyEdgeDetector()
        self.imaginator = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels // 2, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels // 2, 1, 3, 1, 1),
            nn.Sigmoid(),
        )

    def get_gt_edge(self, hr_images):
        with torch.no_grad():
            return self.edge_detector(hr_images)

    def forward(self, blurry_images):
        return self.imaginator(blurry_images)
