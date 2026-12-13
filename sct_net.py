"""Soft color transport and the local-restoration base of SCT-CalibNet."""
import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels * 2, 1), nn.GELU(),
            nn.Conv2d(channels * 2, channels, 1))

    def forward(self, x):
        return x + self.body(x)


class SCTNet(nn.Module):
    def __init__(self, experts=4, bins=64, knots=33, width=32, residual_mode='additive'):
        super().__init__()
        if residual_mode not in ('additive', 'bounded'):
            raise ValueError(residual_mode)
        self.residual_mode = residual_mode
        self.experts, self.bins, self.knots = experts, bins, knots
        self.register_buffer('centers', torch.linspace(0, 1, bins))
        self.token_in = nn.Linear(4, 96)
        layer = nn.TransformerEncoderLayer(96, 4, 192, dropout=0.0,
                                           activation='gelu', batch_first=True)
        self.hist_encoder = nn.TransformerEncoder(layer, 2)
        self.statistics = nn.Linear(12, 96)
        self.curve_head = nn.Linear(96, experts * 3 * (knots - 1))
        # Small independent initial experts avoid identical-expert routing symmetry.
        nn.init.normal_(self.curve_head.weight, std=0.001)
        nn.init.zeros_(self.curve_head.bias)
        self.context = nn.Sequential(nn.Conv2d(3, 24, 3, padding=1), nn.GELU(),
                                     ResidualBlock(24), nn.Conv2d(24, experts + 1, 1))
        self.stem = nn.Conv2d(9, width, 3, padding=1)
        self.e0 = nn.Sequential(ResidualBlock(width), ResidualBlock(width))
        self.down1 = nn.Conv2d(width, width * 2, 3, stride=2, padding=1)
        self.e1 = nn.Sequential(ResidualBlock(width * 2), ResidualBlock(width * 2))
        self.down2 = nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1)
        self.mid = nn.Sequential(ResidualBlock(width * 4), ResidualBlock(width * 4))
        self.up1 = nn.Conv2d(width * 4, width * 2, 1)
        self.d1 = nn.Sequential(ResidualBlock(width * 2), ResidualBlock(width * 2))
        self.up0 = nn.Conv2d(width * 2, width, 1)
        self.d0 = nn.Sequential(ResidualBlock(width), ResidualBlock(width))
        self.output = nn.Conv2d(width, 3, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def distribution(self, x):
        # Full-image context: area resize, never a random crop for histogram alone.
        small = F.interpolate(x, size=(64, 64), mode='area')
        flat = small.flatten(2)
        distance = (flat.unsqueeze(-1) - self.centers).abs()
        assignment = (1 - distance * (self.bins - 1)).clamp_min(0)
        hist = assignment.sum(2)
        hist = hist / hist.sum(-1, keepdim=True).clamp_min(1e-8)
        positions = self.centers.view(1, -1, 1).expand(x.shape[0], -1, -1)
        tokens = self.token_in(torch.cat((hist.transpose(1, 2), positions), -1))
        mean = flat.mean(-1)
        centered = flat - mean.unsqueeze(-1)
        cov = torch.bmm(centered, centered.transpose(1, 2)) / flat.shape[-1]
        z = self.hist_encoder(tokens).mean(1) + self.statistics(
            torch.cat((mean, cov.flatten(1)), 1))
        logits = self.curve_head(z).view(-1, self.experts, 3, self.knots - 1)
        steps = 0.5 + 1.5 * logits.sigmoid()
        steps = steps / steps.sum(-1, keepdim=True)
        curves = F.pad(steps.cumsum(-1), (1, 0), value=0)
        return curves

    def transport(self, x, curves):
        b, c, h, w = x.shape
        location = x.flatten(2) * (self.knots - 1)
        index = location.floor().long().clamp(0, self.knots - 2)
        fraction = (location - index).unsqueeze(1)
        index = index.unsqueeze(1).expand(-1, self.experts, -1, -1)
        lo, hi = curves.gather(-1, index), curves.gather(-1, index + 1)
        mapped = (lo + (hi - lo) * fraction).view(b, self.experts, c, h, w)
        size = (max(1, h // 8), max(1, w // 8))
        context = self.context(F.interpolate(x, size=size, mode='area'))
        context = F.interpolate(context, size=(h, w), mode='bilinear', align_corners=False)
        routing = context[:, :self.experts].softmax(1)
        alpha = context[:, self.experts:].sigmoid()
        mixture = (routing.unsqueeze(2) * mapped).sum(1)
        return x + alpha * (mixture - x), routing, alpha

    def forward(self, x, return_aux=False):
        if x.ndim != 4 or x.shape[1] != 3 or min(x.shape[-2:]) < 4:
            raise ValueError('Expected Bx3xHxW RGB, H/W >= 4')
        if not x.is_floating_point() or not torch.isfinite(x).all():
            raise ValueError('Expected finite floating input')
        if x.min() < 0 or x.max() > 1:
            raise ValueError('Expected input range [0,1]')
        curves = self.distribution(x)
        corrected, routing, alpha = self.transport(x, curves)
        # A normalized box high pass, not a claim of wavelet decomposition.
        low = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode='replicate'), 3, stride=1)
        f0 = self.e0(self.stem(torch.cat((x, corrected, x - low), 1)))
        f1 = self.e1(self.down1(f0))
        f2 = self.mid(self.down2(f1))
        d1 = self.d1(F.interpolate(self.up1(f2), size=f1.shape[-2:],
                                   mode='bilinear', align_corners=False) + f1)
        d0 = self.d0(F.interpolate(self.up0(d1), size=f0.shape[-2:],
                                   mode='bilinear', align_corners=False) + f0)
        residual = self.output(d0).tanh()
        if self.residual_mode == 'bounded':
            # Image-dependent feasible residual interval [-C, 1-C].
            # Unlike hard output clipping, gradients remain through the head.
            y = corrected + torch.where(residual >= 0,
                                         (1 - corrected) * residual, corrected * residual)
        else:
            y = corrected + 0.25 * residual
        if return_aux:
            return y, {'curves': curves, 'routing': routing, 'alpha': alpha,
                       'corrected': corrected}
        return y
