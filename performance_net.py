"""SCT-CalibNet spatial refinement with NAFNet-style gated blocks.

SimpleGate, simplified channel attention, and the two-branch residual design
follow Chen et al., Simple Baselines for Image Restoration, ECCV 2022.
https://github.com/megvii-research/NAFNet"""
import torch
from torch import nn
from torch.nn import functional as F

from capacity_net import CapacitySCTNet


class ChannelLayerNorm(nn.Module):
    """Layer normalization over channels at each pixel, with learned affine."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        variance = (x - mean).square().mean(1, keepdim=True)
        return (x - mean) * torch.rsqrt(variance + self.eps) * self.weight + self.bias


class GatedRefinementBlock(nn.Module):
    """Depthwise spatial mixing, channel gating and a gated feed-forward path."""

    def __init__(self, channels):
        super().__init__()
        self.norm1 = ChannelLayerNorm(channels)
        self.expand1 = nn.Conv2d(channels, 2 * channels, 1)
        self.spatial = nn.Conv2d(2 * channels, 2 * channels, 3, padding=1,
                                 groups=2 * channels)
        self.attention = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                       nn.Conv2d(channels, channels, 1))
        self.project1 = nn.Conv2d(channels, channels, 1)
        self.norm2 = ChannelLayerNorm(channels)
        self.expand2 = nn.Conv2d(channels, 2 * channels, 1)
        self.project2 = nn.Conv2d(channels, channels, 1)
        self.beta = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    @staticmethod
    def gate(x):
        a, b = x.chunk(2, dim=1)
        return a * b

    def forward(self, x):
        local = self.gate(self.spatial(self.expand1(self.norm1(x))))
        local = self.project1(local * self.attention(local))
        y = x + self.beta * local
        feedforward = self.project2(self.gate(self.expand2(self.norm2(y))))
        return y + self.gamma * feedforward


def blocks(channels, count):
    return nn.Sequential(*(GatedRefinementBlock(channels) for _ in range(count)))


class SpatialRefiner(nn.Module):
    """Three-scale encoder/decoder with 48/96/192 channels and 12 blocks."""

    def __init__(self, width=48):
        super().__init__()
        self.stem = nn.Conv2d(9, width, 3, padding=1)
        self.encoder0 = blocks(width, 2)
        self.down1 = nn.Conv2d(width, width * 2, 3, stride=2, padding=1)
        self.encoder1 = blocks(width * 2, 2)
        self.down2 = nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1)
        self.middle = blocks(width * 4, 4)
        self.up1 = nn.Conv2d(width * 4, width * 2, 1)
        self.decoder1 = blocks(width * 2, 2)
        self.up0 = nn.Conv2d(width * 2, width, 1)
        self.decoder0 = blocks(width, 2)
        self.output = nn.Conv2d(width, 3, 3, padding=1)
        # This is the only identity condition needed for the added branch.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, base):
        f0 = self.encoder0(self.stem(torch.cat((x, base, base - x), dim=1)))
        f1 = self.encoder1(self.down1(f0))
        f2 = self.middle(self.down2(f1))
        d1 = self.decoder1(f1 + F.interpolate(self.up1(f2), size=f1.shape[-2:],
                                             mode='bilinear', align_corners=False))
        d0 = self.decoder0(f0 + F.interpolate(self.up0(d1), size=f0.shape[-2:],
                                             mode='bilinear', align_corners=False))
        return self.output(d0).tanh()


class PerformanceSCTNet(CapacitySCTNet):
    """Refine the v7 result with a full-range, bounded spatial correction.

    For base in [0,1] and residual in [-1,1], the output is in [0,1].
    This bound does not establish monotonicity of the complete network or
    improved perceptual quality.  No clamp hides out-of-range predictions.
    """

    def __init__(self, experts=4, bins=64, knots=33, width=32, refiner_width=48):
        super().__init__(experts=experts, bins=bins, knots=knots, width=width)
        self.refiner = SpatialRefiner(width=refiner_width)

    @staticmethod
    def apply_residual(base, residual):
        return base + torch.where(residual >= 0, (1 - base) * residual,
                                   base * residual)

    def forward(self, x, return_aux=False):
        result = super().forward(x, return_aux=return_aux)
        if return_aux:
            base, aux = result
        else:
            base = result
        residual = self.refiner(x, base)
        y = self.apply_residual(base, residual)
        if return_aux:
            aux['refinement_base'] = base
            aux['refinement_residual'] = residual
            return y, aux
        return y


def build_model(variant):
    """Construct a CPU model for the unchanged-v7 and larger-v8 arms."""
    if variant == 'capacity':
        return CapacitySCTNet()
    if variant == 'performance':
        return PerformanceSCTNet()
    raise ValueError('Unknown model variant: ' + str(variant))
