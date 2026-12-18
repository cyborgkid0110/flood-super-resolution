import torch
from torch import nn

from floodsr.models.base import SRModel
from floodsr.models.common import ChannelAttention, Upsampler, conv3, factorize_scale
from floodsr.registry import register_model


class RCAB(nn.Module):
    def __init__(self, filters: int, reduction: int):
        super().__init__()
        self.body = nn.Sequential(
            conv3(filters, filters), nn.ReLU(inplace=True), conv3(filters, filters), ChannelAttention(filters, reduction)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class ResidualGroup(nn.Module):
    def __init__(self, filters: int, n_rcab: int, reduction: int):
        super().__init__()
        self.body = nn.Sequential(*[RCAB(filters, reduction) for _ in range(n_rcab)], conv3(filters, filters))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


@register_model("rcan")
class RCAN(SRModel):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale: int,
        filters: int = 128,
        n_groups: int = 10,
        n_rcab: int = 5,
        reduction: int = 16,
    ):
        super().__init__(in_channels, out_channels, scale)
        self.head = conv3(in_channels, filters)
        self.body = nn.Sequential(*[ResidualGroup(filters, n_rcab, reduction) for _ in range(n_groups)], conv3(filters, filters))
        self.upsample = Upsampler(filters, scale)
        self.tail = conv3(filters, out_channels)

    @classmethod
    def supported_scale(cls, scale: int, **hp) -> tuple[bool, str]:
        ok, reason = super().supported_scale(scale, **hp)
        if not ok:
            return ok, reason
        if factorize_scale(scale) is None:
            return False, f"RCAN needs scale = 2^a * 3^b (2, 3, 4, 6, 8, 9, ...), got {scale}"
        return True, ""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        feat = feat + self.body(feat)
        return self.tail(self.upsample(feat))
