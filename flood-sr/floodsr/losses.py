import torch
from torch import Tensor


def masked_l1(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    valid = mask.bool()
    error = torch.where(valid, pred - target, 0).abs()
    count = (valid.sum() * pred.shape[1]).clamp_min(1)
    return error.sum(dtype=torch.promote_types(error.dtype, torch.float32)) / count
