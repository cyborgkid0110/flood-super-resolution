import torch
import torch.nn.functional as F
from torch import nn

from floodsr.models.base import SRModel
from floodsr.models.common import ResBlock, conv3
from floodsr.registry import register_model


def _stage(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(conv3(cin, cout), nn.ReLU(inplace=True), ResBlock(cout))


@register_model("resunet")
class ResUNet(SRModel):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale: int,
        filters: int = 128,
        depth: int = 4,
        filter_growth: int = 1,
    ):
        super().__init__(in_channels, out_channels, scale)
        widths = [filters * filter_growth**i for i in range(depth + 1)]
        self.encoder = nn.ModuleList(_stage(c_in, c_out) for c_in, c_out in zip([in_channels, *widths[:-2]], widths[:-1]))
        self.bottleneck = _stage(widths[-2], widths[-1])
        self.decoder = nn.ModuleList(_stage(widths[i + 1] + widths[i], widths[i]) for i in reversed(range(depth)))
        self.out = nn.Conv2d(widths[0], out_channels, 1)

    @classmethod
    def input_multiple(cls, depth: int = 4, **hp) -> int:
        return 2**depth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for stage in self.encoder:
            x = stage(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for stage, skip in zip(self.decoder, reversed(skips)):
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = stage(torch.cat([x, skip], dim=1))
        return F.interpolate(self.out(x), scale_factor=self.scale, mode="bilinear", align_corners=False)
