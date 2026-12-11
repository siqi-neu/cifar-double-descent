"""A single model family with a width dial.

Capacity is varied along one axis only (width multiplier), so that "number of parameters"
is the treatment variable and everything else — depth, kernel size, normalisation, optimiser,
epoch budget — is held fixed. That is what makes the width -> test-error curve interpretable.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_bn(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class WideCNN(nn.Module):
    """3-stage VGG-style CNN. width multiplies the base channel count.

    channels = w / 2w / 4w, so params grow ~ w^2. Starting the sweep at w=4
    (~5k params) is what makes the *interpolation threshold* fall inside the sweep:
    a 4000-sample subset is already fitted to 100% by a 73k-parameter model, so a
    sweep that starts there would never leave the over-parameterised regime.
    """

    def __init__(self, width: int = 1, base: int = 1, num_classes: int = 10,
                 depth_per_stage: int = 2):
        super().__init__()
        c1, c2, c3 = base * width, base * 2 * width, base * 4 * width
        stages = []
        cin = 3
        for cout in (c1, c2, c3):
            for _ in range(depth_per_stage):
                stages.append(_conv_bn(cin, cout))
                cin = cout
            stages.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def make_model(width: int, base: int = 1, **kw) -> nn.Module:
    return WideCNN(width=width, base=base, **kw)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
