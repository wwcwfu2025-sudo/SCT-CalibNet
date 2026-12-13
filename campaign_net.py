"""SCT-CalibNet global statistical conditioning and coarse/detail calibration.

The final network is CalibratedSCTNet. Its bounded residual operator and
gated blocks are defined in performance_net.py. Featurewise affine
conditioning follows FiLM (Perez et al., AAAI 2018)."""
import torch
from torch import nn
from torch.nn import functional as F

from capacity_net import CapacitySCTNet
from performance_net import PerformanceSCTNet, blocks


class GlobalContextCalibrator(nn.Module):
    """Three-scale 32/64/128 branch with global conditioning and two heads."""

    def __init__(self, width=32):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(24, 128), nn.GELU(),
                                     nn.Linear(128, 128), nn.GELU())
        self.film = nn.ModuleList(nn.Linear(128, 2 * channels)
                                  for channels in (width, width * 2, width * 4))
        self.global_color = nn.Linear(128, 3)
        self.stem = nn.Conv2d(9, width, 3, padding=1)
        self.encoder0 = blocks(width, 2)
        self.down1 = nn.Conv2d(width, width * 2, 3, stride=2, padding=1)
        self.encoder1 = blocks(width * 2, 2)
        self.down2 = nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1)
        self.middle = blocks(width * 4, 2)
        self.up1 = nn.Conv2d(width * 4, width * 2, 1)
        self.decoder1 = blocks(width * 2, 2)
        self.up0 = nn.Conv2d(width * 2, width, 1)
        self.decoder0 = blocks(width, 2)
        self.low_output = nn.Conv2d(width * 4, 3, 3, padding=1)
        # A spatially constant bias is removed by the high-pass operator at the
        # zero-logit initialization, so the detail head has no bias parameter.
        self.high_output = nn.Conv2d(width, 3, 3, padding=1, bias=False)
        for module in list(self.film) + [self.global_color, self.low_output, self.high_output]:
            nn.init.zeros_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    @staticmethod
    def statistics(x, base):
        """RGB mean/std/min/max for input and v8 output: B x 24."""
        return torch.cat((CapacitySCTNet.global_statistics(x),
                          CapacitySCTNet.global_statistics(base)), dim=1)

    @staticmethod
    def condition(features, coefficients):
        scale, shift = coefficients.chunk(2, dim=1)
        return features * (1 + .1 * scale.tanh()[:, :, None, None]) + \
            .1 * shift.tanh()[:, :, None, None]

    @staticmethod
    def bounded_highpass(u):
        """For u in [-1,1], return a [-1,1] per-channel zero-mean signal.

        Replicate-padded box5 is a convex local average. The local difference
        lies in [-2,2]; subtracting its spatial mean and dividing by four gives
        the stated bound. Final image differences need not have zero mean,
        because the subsequent bounded image operator scales by its base.
        """
        local = F.avg_pool2d(F.pad(u, (2, 2, 2, 2), mode='replicate'), 5, stride=1)
        high = u - local
        return (high - high.mean((-2, -1), keepdim=True)) / 4

    def forward(self, x, base, return_aux=False):
        statistics = self.statistics(x, base)
        context = self.context(statistics)
        f0 = self.encoder0(self.condition(
            self.stem(torch.cat((x, base, base - x), dim=1)), self.film[0](context)))
        f1 = self.encoder1(self.condition(self.down1(f0), self.film[1](context)))
        f2 = self.middle(self.condition(self.down2(f1), self.film[2](context)))
        low = (self.low_output(f2) + self.global_color(context)[:, :, None, None]).tanh()
        low = F.interpolate(low, size=x.shape[-2:], mode='bilinear', align_corners=False)
        d1 = self.decoder1(f1 + F.interpolate(self.up1(f2), size=f1.shape[-2:],
                                             mode='bilinear', align_corners=False))
        d0 = self.decoder0(f0 + F.interpolate(self.up0(d1), size=f0.shape[-2:],
                                             mode='bilinear', align_corners=False))
        high = self.bounded_highpass(self.high_output(d0).tanh())
        residual = .5 * low + .5 * high
        if return_aux:
            return residual, dict(calibration_low=low, calibration_high=high,
                                  calibration_residual=residual,
                                  calibration_statistics=statistics)
        return residual


class CalibratedSCTNet(PerformanceSCTNet):
    """v8 plus a jointly trainable, initially zero low/high-frequency branch."""

    def __init__(self, experts=4, bins=64, knots=33, width=32,
                 refiner_width=48, calibration_width=32):
        super().__init__(experts=experts, bins=bins, knots=knots, width=width,
                         refiner_width=refiner_width)
        self.calibrator = GlobalContextCalibrator(width=calibration_width)

    def forward(self, x, return_aux=False):
        result = super().forward(x, return_aux=return_aux)
        if return_aux:
            base, aux = result
            residual, calibration_aux = self.calibrator(x, base, return_aux=True)
        else:
            base = result
            residual = self.calibrator(x, base)
        output = self.apply_residual(base, residual)
        if return_aux:
            aux.update(calibration_aux)
            aux['calibration_base'] = base
            return output, aux
        return output


def build_model(architecture):
    """Construct CPU models; callers choose device, training mode and weights."""
    if architecture == 'performance':
        return PerformanceSCTNet()
    if architecture == 'calibrated':
        return CalibratedSCTNet()
    raise ValueError('Unknown campaign architecture: ' + str(architecture))
