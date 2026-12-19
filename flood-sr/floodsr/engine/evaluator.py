from collections.abc import Iterator, Mapping
import csv
import logging
from pathlib import Path
import re

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from floodsr.data.datasets import build_dataset
from floodsr.data.manifest import Manifest
from floodsr.data.scale import check_ckpt_compat
from floodsr.data.transforms import Normalizer
from floodsr.engine.checkpoint import load_checkpoint, model_from_checkpoint
from floodsr.engine.amp import amp_dtype, autocast_ctx
from floodsr.engine.inference import forward_padded, resolve_device
from floodsr.metrics import compute_metrics
from floodsr.models.base import SRModel
from floodsr.registry import get_model_cls
from floodsr.utils.plots import save_comparison
from floodsr.utils.runs import manifest_path, run_dir_of

log = logging.getLogger(__name__)

METHODS = ("sr", "bicubic")
PSNR_CAP = 100.0  # perfect samples have infinite PSNR; cap them so they still count in the statistics


def make_loader(
    ds: Dataset, batch_size: int, num_workers: int, device: torch.device, drop_last: bool = False,
    sampler: Sampler | None = None,
) -> DataLoader:
    workers = {"multiprocessing_context": "spawn", "persistent_workers": True} if num_workers > 0 else {}
    return DataLoader(
        ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, drop_last=drop_last,
        pin_memory=device.type == "cuda", **workers,
    )


def bicubic(lr: torch.Tensor, scale: int) -> torch.Tensor:
    return F.interpolate(lr, scale_factor=scale, mode="bicubic", align_corners=False)


def eval_space(x: np.ndarray, normalizer: Normalizer) -> np.ndarray:
    return normalizer.denormalize(x) if normalizer.kind == "depth" else np.clip(x, 0.0, 1.0)


def sample_metrics(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, normalizer: Normalizer, eval_cfg) -> dict:
    physical = normalizer.kind == "depth"
    return compute_metrics(
        eval_space(pred, normalizer), eval_space(target, normalizer), mask,
        data_range=normalizer.scale if physical else 1.0,
        physical=physical,
        wet_threshold=float(eval_cfg.wet_threshold),
        bounds=tuple(float(b) for b in eval_cfg.depth_classes),
    )


def _plain_meta(meta: Mapping, i: int) -> dict:
    return {k: (v[i].item() if isinstance(v, torch.Tensor) else v[i]) for k, v in meta.items()}


@torch.no_grad()
def predict_loader(model: SRModel, loader: DataLoader, *, multiple: int, device: torch.device, dtype: torch.dtype | None) -> Iterator[dict]:
    model.eval()
    for batch in loader:
        lr = batch["lr"].to(device, non_blocking=True)
        with autocast_ctx(device, dtype):
            sr = forward_padded(model, lr, multiple).float().cpu()
        for i in range(sr.shape[0]):
            yield {"meta": _plain_meta(batch["meta"], i), "lr": batch["lr"][i], "hr": batch["hr"][i],
                   "mask": batch["mask"][i], "sr": sr[i]}


def _stats(name: str, values: list[float]) -> dict[str, float]:
    arr = np.array(values, dtype=np.float64)
    if name == "psnr":
        arr = np.minimum(arr, PSNR_CAP)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"mean": np.nan, "median": np.nan, "std": np.nan, "n": len(values)}
    return {"mean": float(finite.mean()), "median": float(np.median(finite)), "std": float(finite.std()), "n": len(values)}


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def _figure_name(index: int, meta: Mapping) -> str:
    event = re.sub(r"[^\w.-]", "_", str(meta["event"]))
    return f"{index:04d}_{event}_t{meta['t_index']}_y{meta['y0']}x{meta['x0']}.png"


def evaluate(cfg) -> dict:
    ckpt = load_checkpoint(cfg.ckpt)
    manifest = Manifest.load(manifest_path(cfg))
    check_ckpt_compat(
        ckpt, data_scale=manifest.scale, data_channels=manifest.channels, variables=manifest.variables,
        normalizer=manifest.normalizer,
    )
    model, spec = model_from_checkpoint(ckpt)
    normalizer = Normalizer.from_dict(ckpt["normalizer"])
    device = resolve_device(cfg.system.device)
    model.to(device)
    split = cfg.get("split") or "val"
    ds = build_dataset(manifest, split, cfg.data, train=False)
    if len(ds) == 0:
        raise ValueError(f"split '{split}' has no valid samples")
    out_dir = Path(cfg.get("output") or run_dir_of(cfg.ckpt) / f"eval_{split}")
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    n_figs = min(int(cfg.eval.save_figures), len(ds))
    figure_ids = set(np.linspace(0, len(ds) - 1, n_figs).round().astype(int)) if n_figs else set()

    multiple = get_model_cls(spec.name).input_multiple(**spec.hparams)
    loader = make_loader(ds, 1, int(cfg.system.num_workers), device)
    dtype = amp_dtype(device, cfg.system.amp_dtype)
    rows, per_method = [], {m: {} for m in METHODS}
    for index, s in enumerate(predict_loader(model, loader, multiple=multiple, device=device, dtype=dtype)):
        mask = s["mask"].numpy()
        preds = {"sr": s["sr"].numpy(), "bicubic": bicubic(s["lr"][None], spec.scale)[0].numpy()}
        for method, pred in preds.items():
            metrics = sample_metrics(pred, s["hr"].numpy(), mask, normalizer, cfg.eval)
            meta = s["meta"]
            rows.append([index, meta["event"], meta["t_index"], meta["y0"], meta["x0"], method, *metrics.values()])
            for name, value in metrics.items():
                per_method[method].setdefault(name, []).append(value)
        if index in figure_ids:
            save_comparison(
                out_dir / "figures" / _figure_name(index, s["meta"]),
                lr=eval_space(s["lr"].numpy(), normalizer), hr=eval_space(s["hr"].numpy(), normalizer),
                sr=eval_space(preds["sr"], normalizer), mask=mask,
                vmax=float(normalizer.scale) if normalizer.kind == "depth" else 1.0, title=f"{s['meta']['event']} t={s['meta']['t_index']}",
            )
    names = list(per_method["sr"])
    _write_csv(out_dir / "per_sample.csv", ["index", "event", "t_index", "y0", "x0", "method", *names], rows)
    summary = {m: {k: _stats(k, v) for k, v in per_method[m].items()} for m in METHODS}
    _write_csv(
        out_dir / "summary.csv", ["method", "metric", "mean", "median", "std", "n"],
        [[m, k, *stat.values()] for m, metrics in summary.items() for k, stat in metrics.items()],
    )
    log.info("evaluated %d samples of split '%s' -> %s", len(rows) // len(METHODS), split, out_dir)
    return {"out_dir": str(out_dir), "n_samples": len(rows) // len(METHODS), "summary": summary}
