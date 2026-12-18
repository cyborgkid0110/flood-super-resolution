import torch
from torch import nn


def factorize_scale(scale: int) -> list[int] | None:
    if scale < 2:
        return None
    factors = []
    for k in (2, 3):
        while scale % k == 0:
            factors.append(k)
            scale //= k
    return factors if scale == 1 and factors else None


def conv3(cin: int, cout: int) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, 3, padding=1)


class Upsampler(nn.Sequential):
    def __init__(self, filters: int, scale: int):
        factors = factorize_scale(scale)
        if factors is None:
            raise ValueError(f"scale {scale} is not a product of 2s and 3s")
        layers: list[nn.Module] = []
        for k in factors:
            layers += [conv3(filters, filters * k * k), nn.PixelShuffle(k)]
        super().__init__(*layers)


class ResBlock(nn.Module):
    def __init__(self, filters: int, res_scale: float = 1.0):
        super().__init__()
        self.body = nn.Sequential(conv3(filters, filters), nn.ReLU(inplace=True), conv3(filters, filters))
        self.res_scale = res_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x) * self.res_scale


class ChannelAttention(nn.Module):
    def __init__(self, filters: int, reduction: int):
        super().__init__()
        hidden = max(filters // reduction, 1)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(filters, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, filters, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)
