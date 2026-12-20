import math

import torch
from torch import Tensor
import torch.nn.functional as F


def _uniform_filter(image: Tensor, win_size: int) -> Tensor:
    radius = win_size // 2
    for axis, kernel in ((-2, (win_size, 1)), (-1, (1, win_size))):
        size = image.shape[axis]
        index = torch.arange(-radius, size + radius, device=image.device)
        # SciPy reflect repeats the edge pixel.
        index = torch.where(index < 0, -index - 1, torch.minimum(index, 2 * size - 1 - index))
        image = F.avg_pool2d(image.index_select(axis, index), kernel, stride=1)
    return image


def _ssim(pred: Tensor, target: Tensor, valid: Tensor, count: Tensor, data_range: float) -> Tensor:
    win_size = min(7, *pred.shape[-2:])
    win_size -= (win_size + 1) % 2
    if win_size == 1:
        mean_pred, mean_target = pred, target
        covariance_term = 1.0
    else:
        mean_pred = _uniform_filter(pred, win_size)
        mean_target = _uniform_filter(target, win_size)
        n = win_size**2
        norm = n / (n - 1)
        var_pred = norm * (_uniform_filter(pred.square(), win_size) - mean_pred.square())
        var_target = norm * (_uniform_filter(target.square(), win_size) - mean_target.square())
        covar = norm * (_uniform_filter(pred * target, win_size) - mean_pred * mean_target)
        c2 = (0.03 * data_range)**2
        covariance_term = (2 * covar + c2) / (var_pred + var_target + c2)
    c1 = (0.01 * data_range)**2
    luminance = (2 * mean_pred * mean_target + c1) / (mean_pred.square() + mean_target.square() + c1)
    return (luminance * covariance_term).masked_fill(~valid, 0).sum(dim=(1, 2, 3)) / count


def depth_confusion(
    pred: Tensor, target: Tensor, mask: Tensor, bounds: tuple[float, float] = (0.15, 0.30),
) -> Tensor:
    lower, upper = bounds
    target_class = (target >= lower).long() + (target > upper)
    pred_class = (pred >= lower).long() + (pred > upper)
    pairs = (target_class * 3 + pred_class).flatten(1)
    valid = mask.bool().expand_as(pred).reshape_as(pairs)
    counts = pairs.new_zeros((len(pred), 9))
    return counts.scatter_add_(1, pairs, valid.long()).reshape(-1, 3, 3)


def class_recall(conf: Tensor) -> Tensor:
    return conf.diagonal(dim1=-2, dim2=-1).double() / conf.sum(dim=-1)


def compute_metrics(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    *,
    data_range: float,
    physical: bool,
    wet_threshold: float,
    bounds: tuple[float, float],
) -> dict[str, Tensor]:
    """Score BCHW tiles in the same units as data_range, with metres required in physical mode."""
    valid = mask.bool()
    dims = (1, 2, 3)
    count = valid.sum(dim=dims) * pred.shape[1]
    # SSIM subtracts local moments and needs float64 for nearly constant windows.
    pred_valid = pred.double().masked_fill(~valid, 0)
    target_valid = target.double().masked_fill(~valid, 0)
    mse = (pred_valid - target_valid).square().sum(dim=dims) / count
    result = {
        "psnr": 20.0 * math.log10(data_range) - 10.0 * mse.log10(),
        "ssim": _ssim(pred_valid, target_valid, valid, count, data_range),
    }
    if physical:
        pred_wet = (pred >= wet_threshold) & valid
        target_wet = (target >= wet_threshold) & valid
        recall = class_recall(depth_confusion(pred, target, valid, bounds))
        result.update(
            rmse=mse.sqrt(),
            csi=(pred_wet & target_wet).sum(dim=dims).double() / (pred_wet | target_wet).sum(dim=dims),
            recall_non=recall[:, 0],
            recall_mild=recall[:, 1],
            recall_severe=recall[:, 2],
        )
    return result
