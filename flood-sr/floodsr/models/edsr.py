import torch
from torch import nn

from floodsr.models.base import SRModel
from floodsr.models.common import ResBlock, Upsampler, conv3, factorize_scale
from floodsr.registry import register_model


@register_model("edsr")
class EDSR(SRModel):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale: int,
        filters: int = 128,
        n_resblocks: int = 32,
        res_scale: float = 1.0,
    ):
        super().__init__(in_channels, out_channels, scale)
        self.head = conv3(in_channels, filters)
        self.body = nn.Sequential(*[ResBlock(filters, res_scale) for _ in range(n_resblocks)], conv3(filters, filters))
        self.upsample = Upsampler(filters, scale)
        self.tail = conv3(filters, out_channels)

    @classmethod
    def supported_scale(cls, scale: int, **hp) -> tuple[bool, str]:
        ok, reason = super().supported_scale(scale, **hp)
        if not ok:
            return ok, reason
        if factorize_scale(scale) is None:
            return False, f"EDSR needs scale = 2^a * 3^b (2, 3, 4, 6, 8, 9, ...), got {scale}"
        return True, ""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        feat = feat + self.body(feat)
        return self.tail(self.upsample(feat))
