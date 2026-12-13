"""Bounded local restoration with global-statistics-conditioned RGB tone curves."""
import torch
from torch import nn

from sct_net import SCTNet


class CapacitySCTNet(SCTNet):
    """Apply four bounded, monotone RGB tone steps to the bounded SCT output."""

    def __init__(self, experts=4, bins=64, knots=33, width=32):
        super().__init__(experts=experts, bins=bins, knots=knots, width=width,
                         residual_mode='bounded')
        self.tone_head = nn.Sequential(
            nn.Linear(12, 64), nn.GELU(),
            nn.Linear(64, 64), nn.GELU(),
            nn.Linear(64, 12))
        nn.init.zeros_(self.tone_head[-1].weight)
        nn.init.zeros_(self.tone_head[-1].bias)

    @staticmethod
    def global_statistics(x):
        """Full-input RGB mean, population std, min and max; shape B x 12."""
        flat = x.flatten(2)
        return torch.cat((flat.mean(2), flat.std(2, unbiased=False),
                          flat.min(2).values, flat.max(2).values), dim=1)

    @staticmethod
    def apply_tone(y, coefficients):
        """Apply coefficients of shape B x 4 x 3, shared over spatial axes.

        For y in [0,1] and each coefficient in [-1,1], every step is
        nondecreasing and maps [0,1] into itself. No output clamp is added.
        """
        for step in range(4):
            a = coefficients[:, step, :, None, None]
            y = y + a * y * (1 - y)
        return y

    def forward(self, x, return_aux=False):
        # Delegate validation and every inherited operation to the original SCT.
        result = super().forward(x, return_aux=return_aux)
        if return_aux:
            y, aux = result
        else:
            y = result
        coefficients = self.tone_head(self.global_statistics(x)).tanh()
        coefficients = coefficients.reshape(x.shape[0], 4, 3)
        y = self.apply_tone(y, coefficients)
        if return_aux:
            aux['tone_coefficients'] = coefficients
            return y, aux
        return y


def build_model(variant):
    """Return a CPU model for the matched bounded/capacity experiment arms."""
    if variant == 'bounded':
        return SCTNet(residual_mode='bounded')
    if variant == 'capacity':
        return CapacitySCTNet()
    raise ValueError('Unknown model variant: ' + str(variant))
