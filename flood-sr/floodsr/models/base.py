import torch
from torch import nn


class SRModel(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, scale: int):
        super().__init__()
        ok, reason = self.supported_scale(scale)
        if not ok:
            raise ValueError(reason)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.scale = scale

    @classmethod
    def supported_scale(cls, scale: int, **hp) -> tuple[bool, str]:
        if isinstance(scale, bool) or not isinstance(scale, int) or scale < 2:
            return False, f"scale must be an integer >= 2, got {scale!r}"
        return True, ""

    @classmethod
    def input_multiple(cls, **hp) -> int:
        return 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
