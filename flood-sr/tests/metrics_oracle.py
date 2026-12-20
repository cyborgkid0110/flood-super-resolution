import math

import numpy as np
from skimage.metrics import structural_similarity


def _mse(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    valid = np.asarray(mask[0], dtype=bool)
    if not valid.any():
        return math.nan
    error = np.subtract(pred[:, valid], target[:, valid], dtype=np.float64)
    return float(np.mean(np.square(error)))


def psnr(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, data_range: float) -> float:
    mse = _mse(pred, target, mask)
    if mse == 0.0:
        return math.inf
    return 20.0 * math.log10(data_range) - 10.0 * math.log10(mse)


def ssim(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, data_range: float) -> float:
    valid = np.asarray(mask[0], dtype=bool)
    if not valid.any():
        return math.nan
    win_size = min(7, *valid.shape)
    if win_size % 2 == 0:
        win_size -= 1
    scores = []
    for pred_channel, target_channel in zip(pred, target):
        _, ssim_map = structural_similarity(
            np.where(valid, pred_channel, 0).astype(np.float64),
            np.where(valid, target_channel, 0).astype(np.float64),
            data_range=data_range,
            win_size=win_size,
            use_sample_covariance=win_size > 1,
            full=True,
        )
        scores.append(ssim_map[valid].mean())
    return float(np.mean(scores))


def rmse(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    return math.sqrt(_mse(pred, target, mask))


def csi(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, threshold: float) -> float:
    valid = np.asarray(mask[0], dtype=bool)
    pred_wet = pred[:, valid] >= threshold
    target_wet = target[:, valid] >= threshold
    union = np.count_nonzero(pred_wet | target_wet)
    if union == 0:
        return math.nan
    return np.count_nonzero(pred_wet & target_wet) / union


def _depth_class(values: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    lower, upper = bounds
    return (values >= lower).astype(np.intp) + (values > upper)


def depth_confusion(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    bounds: tuple[float, float] = (0.15, 0.30),
) -> np.ndarray:
    valid = np.asarray(mask[0], dtype=bool)
    target_class = _depth_class(target[:, valid], bounds)
    pred_class = _depth_class(pred[:, valid], bounds)
    pairs = target_class.ravel() * 3 + pred_class.ravel()
    return np.bincount(pairs, minlength=9).reshape(3, 3)


def class_recall(conf: np.ndarray) -> np.ndarray:
    totals = conf.sum(axis=1)
    return np.divide(conf.diagonal(), totals, out=np.full(3, np.nan), where=totals != 0)


def compute_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    *,
    data_range: float,
    physical: bool,
    wet_threshold: float,
    bounds: tuple[float, float],
) -> dict[str, float]:
    """Use the same units for depths and data_range, with metres required in physical mode."""
    result = {
        "psnr": psnr(pred, target, mask, data_range),
        "ssim": ssim(pred, target, mask, data_range),
    }
    if physical:
        recall = class_recall(depth_confusion(pred, target, mask, bounds))
        result.update(
            rmse=rmse(pred, target, mask),
            csi=csi(pred, target, mask, wet_threshold),
            recall_non=float(recall[0]),
            recall_mild=float(recall[1]),
            recall_severe=float(recall[2]),
        )
    return result
