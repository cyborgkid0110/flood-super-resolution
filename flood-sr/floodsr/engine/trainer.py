import bisect
import csv
import json
import logging
import math
from pathlib import Path
import time

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Sampler, Subset
from torch.utils.tensorboard import SummaryWriter

from floodsr.data.datasets import build_dataset
from floodsr.data.manifest import Manifest
from floodsr.data.scale import check_ckpt_compat, resolve_model_spec
from floodsr.data.transforms import Normalizer
from floodsr.engine.checkpoint import load_checkpoint, save_checkpoint
from floodsr.engine.evaluator import PSNR_CAP, make_eval_loader, make_loader, predict_loader, sample_metrics
from floodsr.engine.amp import amp_dtype, autocast_ctx
from floodsr.engine.inference import resolve_device
from floodsr.losses import masked_l1
from floodsr.models import build_model
from floodsr.registry import get_model_cls
from floodsr.utils.runs import make_run_dir, manifest_path, run_dir_of
from floodsr.utils.seed import seed_everything

log = logging.getLogger(__name__)

METRIC_COLUMNS = ["epoch", "step", "lr", "train_loss", "val_loss", "val_psnr", "val_ssim", "epoch_time_s"]
OOM_HINT = "CUDA out of memory: lower train.batch_size, data.patch_lr or model.filters (or set system.amp_dtype=auto)"


def make_lr_scheduler(optimizer: torch.optim.Optimizer, milestones: list[int], lrs: list[float]) -> LambdaLR:
    if len(lrs) != len(milestones) + 1:
        raise ValueError(f"lr_schedule needs len(lrs) == len(milestones) + 1, got {len(lrs)} and {len(milestones)}")
    base = optimizer.param_groups[0]["lr"]
    return LambdaLR(optimizer, lambda step: lrs[bisect.bisect_right(milestones, step)] / base)


class EpochSampler(Sampler[int]):
    """Yields global sample indices so a resumed epoch draws the same items as an uninterrupted run."""

    def __init__(self, n: int) -> None:
        self.n, self.start = n, 0

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        return iter(range(self.start, self.start + self.n))


def _optimizer_step(optimizer, scaler) -> bool:
    if scaler is None:
        optimizer.step()
        return True
    scaler.step(optimizer)
    before = scaler.get_scale()
    scaler.update()
    return scaler.get_scale() >= before  # a lower scale means the step was skipped on inf/nan grads


def _mean_finite(values: list[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    return float(np.mean(finite)) if finite else math.nan


def validate(
    model, loader: DataLoader, normalizer: Normalizer, cfg, *, multiple: int, device: torch.device, dtype: torch.dtype | None
) -> dict:
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    count = torch.zeros((), dtype=torch.int64, device=device)
    psnr, ssim = [], []
    for batch in predict_loader(model, loader, multiple=multiple, device=device, dtype=dtype):
        sr, hr, mask = (batch[k] for k in ("sr", "hr", "mask"))
        n = mask.bool().sum() * hr.shape[1]
        loss_sum += masked_l1(sr, hr, mask).double() * n
        count += n
        metrics = sample_metrics(sr, hr, mask, normalizer, cfg.eval)
        scores = torch.stack((metrics["psnr"].clamp_max(PSNR_CAP), metrics["ssim"])).cpu().tolist()
        psnr.extend(scores[0])
        ssim.extend(scores[1])
    return {"loss": (loss_sum / count).item(), "psnr": _mean_finite(psnr), "ssim": _mean_finite(ssim)}


def _train_epoch(model, loader, optimizer, scheduler, scaler, *, accum: int, device: torch.device, dtype: torch.dtype | None) -> tuple[float, int, float]:
    model.train()
    total = torch.zeros((), device=device)
    steps, last_lr = 0, optimizer.param_groups[0]["lr"]
    optimizer.zero_grad(set_to_none=True)
    for i, batch in enumerate(loader, 1):
        lr, hr, mask = (batch[k].to(device, non_blocking=True) for k in ("lr", "hr", "mask"))
        with autocast_ctx(device, dtype):
            sr = model(lr)
        loss = masked_l1(sr.float(), hr, mask)
        (scaler.scale(loss / accum) if scaler else loss / accum).backward()
        total += loss.detach()
        if i % accum == 0:
            last_lr = optimizer.param_groups[0]["lr"]
            if _optimizer_step(optimizer, scaler):
                scheduler.step()
                steps += 1
            optimizer.zero_grad(set_to_none=True)
    return float(total) / max(i, 1), steps, last_lr


def _append_row(path: Path, row: dict) -> None:
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def _build_optimizer(model, opt_cfg) -> torch.optim.Optimizer:
    if str(opt_cfg.name).lower() != "adam":
        raise ValueError(f"unsupported optimizer '{opt_cfg.name}', only 'adam' is implemented")
    # base lr 1.0 so the scheduler lambda yields the absolute lr
    return torch.optim.Adam(model.parameters(), lr=1.0, betas=tuple(opt_cfg.betas))


def train(cfg) -> Path:
    try:
        return _train(cfg)
    except torch.cuda.OutOfMemoryError as err:
        raise RuntimeError(OOM_HINT) from err


def _train(cfg) -> Path:
    seed_everything(int(cfg.system.seed))
    device = resolve_device(cfg.system.device)
    manifest = Manifest.load(manifest_path(cfg))
    spec = resolve_model_spec(
        cfg.model, data_scale=manifest.scale, data_channels=manifest.channels, patch_lr=cfg.data.get("patch_lr")
    )
    tcfg = cfg.train
    accum, steps_per_epoch, batch = int(tcfg.grad_accum), int(tcfg.steps_per_epoch), int(tcfg.batch_size)
    train_ds = build_dataset(
        manifest, "train", cfg.data, train=True, length=steps_per_epoch * accum * batch, seed=int(cfg.system.seed)
    )
    val_ds = build_dataset(manifest, "val", cfg.data, train=False)
    if len(val_ds) == 0:
        raise ValueError("val split has no valid samples")
    workers = int(cfg.system.num_workers)
    sampler = EpochSampler(len(train_ds))
    train_loader = make_loader(train_ds, batch, workers, device, drop_last=True, sampler=sampler)
    val_max = tcfg.get("val_max_samples")
    if val_max is not None:
        if int(val_max) < 1:
            raise ValueError(f"train.val_max_samples must be >= 1 or null, got {val_max}")
        val_ds = Subset(val_ds, range(min(int(val_max), len(val_ds))))
    val_every = int(tcfg.get("val_every") or 1)
    val_loader = make_eval_loader(val_ds, cfg, device)

    model = build_model({"name": spec.name, **spec.hparams}, spec.in_channels, spec.out_channels, spec.scale).to(device)
    optimizer = _build_optimizer(model, tcfg.optimizer)
    scheduler = make_lr_scheduler(optimizer, list(tcfg.lr_schedule.milestones), list(tcfg.lr_schedule.lrs))
    dtype = amp_dtype(device, cfg.system.amp_dtype)
    log.info("amp dtype: %s%s", dtype or "off", " (GradScaler)" if dtype == torch.float16 else "")
    scaler = torch.amp.GradScaler(device.type) if dtype == torch.float16 else None

    epoch = step = 0
    best_val, best_epoch, prior_time, bad_epochs = math.inf, None, 0.0, 0
    resume = cfg.get("resume")
    if resume:
        ckpt = load_checkpoint(resume, map_location=device)
        check_ckpt_compat(
            ckpt, data_scale=manifest.scale, data_channels=manifest.channels, variables=manifest.variables,
            normalizer=manifest.normalizer,
        )
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if scaler and ckpt["scaler"]:
            scaler.load_state_dict(ckpt["scaler"])
        epoch, step, best_val = ckpt["epoch"], ckpt["step"], ckpt["best_val"]
        bad_epochs = int(ckpt.get("extra", {}).get("bad_epochs", 0))
        run_dir = run_dir_of(resume)
        prior = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
        best_epoch, prior_time = prior.get("best_epoch"), prior.get("train_time_s", 0.0)
    else:
        run_dir = make_run_dir(cfg.paths.runs_dir, spec.name, cfg.data.name, spec.scale, cfg.get("tag"), cfg)

    normalizer = Normalizer.from_dict(manifest.normalizer)
    multiple = get_model_cls(spec.name).input_multiple(**spec.hparams)
    es = tcfg.early_stopping
    stopped_early = False
    started = time.perf_counter()
    writer = SummaryWriter(run_dir / "tb")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def save(name: str) -> None:
        save_checkpoint(
            run_dir / "checkpoints" / name, model=model, model_spec=spec, normalizer=manifest.normalizer,
            variables=manifest.variables, optimizer=optimizer, scheduler=scheduler, scaler=scaler, epoch=epoch,
            step=step, best_val=best_val, cfg=OmegaConf.to_container(cfg, resolve=True), dx_hr=manifest.meta.get("dx_hr"),
            extra={"bad_epochs": bad_epochs},
        )

    try:
        while epoch < int(tcfg.epochs):
            epoch_start = time.perf_counter()
            sampler.start = epoch * len(sampler)
            train_loss, n_steps, last_lr = _train_epoch(
                model, train_loader, optimizer, scheduler, scaler, accum=accum, device=device, dtype=dtype
            )
            step += n_steps
            epoch += 1
            val = None
            if epoch % val_every == 0 or epoch == int(tcfg.epochs):
                val = validate(model, val_loader, normalizer, cfg, multiple=multiple, device=device, dtype=dtype)
            improved = val is not None and val["loss"] < best_val
            if improved:
                best_val, best_epoch, bad_epochs = val["loss"], epoch, 0
            elif val is not None:
                bad_epochs += 1
            row = {
                "epoch": epoch, "step": step, "lr": last_lr, "train_loss": train_loss,
                "val_loss": "" if val is None else val["loss"], "val_psnr": "" if val is None else val["psnr"],
                "val_ssim": "" if val is None else val["ssim"], "epoch_time_s": time.perf_counter() - epoch_start,
            }
            _append_row(run_dir / "metrics.csv", row)
            for key in METRIC_COLUMNS[2:]:
                if row[key] != "":
                    writer.add_scalar(key, row[key], epoch)
            save("last.pt")
            if improved:
                save("best.pt")
            log.info("epoch %d/%d train %.5f %s (%.1fs)", epoch, tcfg.epochs, train_loss,
                     "no val" if val is None else f"val {val['loss']:.5f} psnr {val['psnr']:.2f} ssim {val['ssim']:.4f}",
                     row["epoch_time_s"])
            if es.enabled and bad_epochs >= int(es.patience):
                stopped_early = True
                break
    finally:
        writer.close()

    summary = {
        "best_val": best_val, "best_epoch": best_epoch, "epochs_run": epoch, "steps": step,
        "stopped_early": stopped_early, "train_time_s": prior_time + time.perf_counter() - started,
    }
    if device.type == "cuda":
        summary["peak_cuda_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return run_dir
