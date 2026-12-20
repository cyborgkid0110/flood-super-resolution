import torch

from floodsr import metrics


def compute_metrics(pred, target, mask, **kwargs):
    tensors = [torch.as_tensor(x)[None] for x in (pred, target, mask)]
    return {name: values[0].item() for name, values in metrics.compute_metrics(*tensors, **kwargs).items()}


def _score(name, pred, target, mask, data_range=1.0, threshold=0.15):
    return compute_metrics(
        pred, target, mask, data_range=data_range, physical=name in {"rmse", "csi"},
        wet_threshold=threshold, bounds=(0.15, 0.30),
    )[name]


def psnr(pred, target, mask, data_range):
    return _score("psnr", pred, target, mask, data_range=data_range)


def ssim(pred, target, mask, data_range):
    return _score("ssim", pred, target, mask, data_range=data_range)


def rmse(pred, target, mask):
    return _score("rmse", pred, target, mask)


def csi(pred, target, mask, threshold):
    return _score("csi", pred, target, mask, threshold=threshold)


def depth_confusion(pred, target, mask):
    tensors = [torch.as_tensor(x)[None] for x in (pred, target, mask)]
    return metrics.depth_confusion(*tensors)[0].numpy()


def class_recall(conf):
    return metrics.class_recall(torch.as_tensor(conf)[None])[0].numpy()
