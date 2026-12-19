import csv
import json

import pytest
import torch
from omegaconf import OmegaConf

from engine_fixtures import TINY_RCAN, make_cfg, make_grid_manifest, make_png_manifest, save_manifest
from floodsr.engine import trainer
from floodsr.engine.checkpoint import load_checkpoint
from floodsr.utils.runs import make_run_dir


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def png_cfg(tmp_path, **kw):
    cfg = make_cfg(tmp_path, "png_tiny", TINY_RCAN, **kw)
    save_manifest(cfg, make_png_manifest(tmp_path))
    return cfg


def test_lr_schedule():
    opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = trainer.make_lr_scheduler(opt, milestones=[3], lrs=[1e-4, 5e-5])
    seen = []
    for _ in range(5):
        seen.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert seen == pytest.approx([1e-4, 1e-4, 1e-4, 5e-5, 5e-5])


def test_make_run_dir(tmp_path):
    cfg = OmegaConf.create({"a": 1})
    run = make_run_dir(tmp_path, "rcan", "png", 4, tag="t", cfg=cfg)
    assert run.name.endswith("_rcan_png_x4_t")
    assert all((run / d).is_dir() for d in ("checkpoints", "figures", "tb"))
    assert OmegaConf.load(run / "config.yaml").a == 1
    again = make_run_dir(tmp_path, "rcan", "png", 4, tag="t", cfg=cfg)
    assert again != run


def test_train_smoke_png(tmp_path):
    run = trainer.train(png_cfg(tmp_path))
    assert (run / "checkpoints" / "best.pt").exists() and (run / "checkpoints" / "last.pt").exists()
    assert (run / "config.yaml").exists()
    rows = read_rows(run / "metrics.csv")
    assert [r["epoch"] for r in rows] == ["1", "2"]
    assert list(rows[0]) == ["epoch", "step", "lr", "train_loss", "val_loss", "val_psnr", "val_ssim", "epoch_time_s"]
    assert [r["step"] for r in rows] == ["2", "4"]
    summary = json.loads((run / "summary.json").read_text())
    assert summary["train_time_s"] > 0 and summary["epochs_run"] == 2
    ckpt = load_checkpoint(run / "checkpoints" / "last.pt")
    assert ckpt["model_spec"]["scale"] == 2 and ckpt["variables"] == ["r", "g", "b"] and ckpt["epoch"] == 2


def test_train_grid_stores_dx_hr(tmp_path):
    cfg = make_cfg(tmp_path, "grid_tiny", TINY_RCAN, patch_lr=8, epochs=1)
    save_manifest(cfg, make_grid_manifest(tmp_path))
    run = trainer.train(cfg)
    ckpt = load_checkpoint(run / "checkpoints" / "best.pt")
    assert ckpt["dx_hr"] == 1.0 and ckpt["normalizer"]["kind"] == "depth"
    assert float(read_rows(run / "metrics.csv")[0]["val_psnr"]) == float(read_rows(run / "metrics.csv")[0]["val_psnr"])


def test_early_stopping(tmp_path):
    cfg = png_cfg(tmp_path, epochs=10, lr_schedule={"milestones": [100], "lrs": [0.0, 0.0]},
                  early_stopping={"enabled": True, "patience": 1})
    run = trainer.train(cfg)
    assert len(read_rows(run / "metrics.csv")) == 2
    assert json.loads((run / "summary.json").read_text())["stopped_early"] is True


def test_early_stopping_disabled(tmp_path):
    cfg = png_cfg(tmp_path, epochs=3, lr_schedule={"milestones": [100], "lrs": [0.0, 0.0]},
                  early_stopping={"enabled": False, "patience": 1})
    assert len(read_rows(trainer.train(cfg) / "metrics.csv")) == 3


def test_resume(tmp_path):
    cfg = png_cfg(tmp_path, epochs=2)
    run = trainer.train(cfg)
    cfg.train.epochs = 4
    cfg.resume = str(run / "checkpoints" / "last.pt")
    assert trainer.train(cfg) == run
    rows = read_rows(run / "metrics.csv")
    assert [r["epoch"] for r in rows] == ["1", "2", "3", "4"]
    assert [r["step"] for r in rows] == ["2", "4", "6", "8"]
    assert [float(r["lr"]) for r in rows] == pytest.approx([1e-3, 5e-4, 5e-4, 5e-4])
    assert load_checkpoint(run / "checkpoints" / "last.pt")["step"] == 8


def test_grad_accum_counts_optimizer_steps(tmp_path):
    run = trainer.train(png_cfg(tmp_path, epochs=1, grad_accum=2))
    assert read_rows(run / "metrics.csv")[0]["step"] == "2"


def test_resume_rejects_other_data(tmp_path):
    run = trainer.train(png_cfg(tmp_path, epochs=1))
    cfg = make_cfg(tmp_path, "grid_tiny", TINY_RCAN, patch_lr=8, epochs=2)
    save_manifest(cfg, make_grid_manifest(tmp_path))
    cfg.resume = str(run / "checkpoints" / "last.pt")
    with pytest.raises(Exception, match="variables|channels"):
        trainer.train(cfg)


def test_oom_message(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(trainer, "masked_l1", boom)
    with pytest.raises(RuntimeError, match="train.batch_size.*data.patch_lr.*model.filters"):
        trainer.train(png_cfg(tmp_path))


def test_train_with_spawned_workers(tmp_path):
    cfg = make_cfg(tmp_path, "grid_tiny", TINY_RCAN, patch_lr=8, epochs=1, steps=2)
    cfg.system.num_workers = 2
    save_manifest(cfg, make_grid_manifest(tmp_path))
    run = trainer.train(cfg)
    assert len(read_rows(run / "metrics.csv")) == 1


def test_build_dataset_seed(tmp_path):
    from floodsr.data.datasets import build_dataset

    manifest = make_png_manifest(tmp_path)
    cfg = OmegaConf.create({"patch_lr": 4})

    def first(seed):
        ds = build_dataset(manifest, "train", cfg, train=True, length=4, seed=seed)
        return torch.cat([ds[i]["lr"].flatten() for i in range(4)])

    assert torch.equal(first(1), first(1))
    assert not torch.equal(first(1), first(2))


def test_train_seed_controls_sampling(tmp_path):
    def loss_for(seed):
        cfg = png_cfg(tmp_path, epochs=1, patch_lr=4)
        cfg.system.seed = seed
        return read_rows(trainer.train(cfg) / "metrics.csv")[0]["train_loss"]

    assert loss_for(1) == loss_for(1)
    assert loss_for(1) != loss_for(2)


def test_val_every_skips_epochs_and_validates_last(tmp_path):
    run = trainer.train(png_cfg(tmp_path, epochs=3, val_every=2))
    rows = read_rows(run / "metrics.csv")
    assert [r["val_loss"] == "" for r in rows] == [True, False, False]
    assert (run / "checkpoints" / "best.pt").exists()


def test_early_stopping_counts_validations(tmp_path):
    cfg = png_cfg(tmp_path, epochs=10, val_every=2, lr_schedule={"milestones": [100], "lrs": [0.0, 0.0]},
                  early_stopping={"enabled": True, "patience": 1})
    assert len(read_rows(trainer.train(cfg) / "metrics.csv")) == 4


def test_val_max_samples_subset_only_in_trainer(tmp_path, monkeypatch):
    sizes = []
    real = trainer.validate

    def spy(model, loader, *a, **k):
        sizes.append(len(loader.dataset))
        return real(model, loader, *a, **k)

    monkeypatch.setattr(trainer, "validate", spy)
    cfg = png_cfg(tmp_path, epochs=1, val_max_samples=1)
    run = trainer.train(cfg)
    assert sizes == [1]
    cfg.ckpt = str(run / "checkpoints" / "best.pt")
    from floodsr.engine.evaluator import evaluate

    assert evaluate(cfg)["n_samples"] == 2


def test_val_max_samples_rejects_zero(tmp_path):
    with pytest.raises(ValueError, match="val_max_samples"):
        trainer.train(png_cfg(tmp_path, val_max_samples=0))


class FakeScaler:
    def __init__(self, skip):
        self.skip, self.scale_value = skip, 1024.0

    def scale(self, loss):
        return loss

    def step(self, optimizer):
        if not self.skip:
            optimizer.step()

    def get_scale(self):
        return self.scale_value

    def update(self):
        self.scale_value = self.scale_value / 2 if self.skip else self.scale_value * 2


def test_optimizer_step_reports_skipped_scaler_step():
    p = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.SGD([p], lr=0.1)
    p.grad = torch.ones(1)
    assert trainer._optimizer_step(opt, FakeScaler(skip=True)) is False and p.item() == 1.0
    assert trainer._optimizer_step(opt, FakeScaler(skip=False)) is True and p.item() < 1.0
    assert trainer._optimizer_step(opt, None) is True


def test_skipped_fp16_steps_do_not_advance_scheduler_or_step_count():
    from torch.utils.data import DataLoader

    model = torch.nn.Conv2d(1, 1, 1)
    opt = torch.optim.Adam(model.parameters(), lr=1.0)
    sched = trainer.make_lr_scheduler(opt, [1], [1e-3, 1e-4])
    batches = [{"lr": torch.rand(2, 1, 4, 4), "hr": torch.rand(2, 1, 4, 4), "mask": torch.ones(2, 1, 4, 4)} for _ in range(3)]
    loader = DataLoader(batches, batch_size=None)
    _, steps, _ = trainer._train_epoch(model, loader, opt, sched, FakeScaler(skip=True), accum=1, device=torch.device("cpu"), dtype=None)
    assert steps == 0 and sched.last_epoch == 0
    _, steps, _ = trainer._train_epoch(model, loader, opt, sched, FakeScaler(skip=False), accum=1, device=torch.device("cpu"), dtype=None)
    assert steps == 3 and sched.last_epoch == 3


def test_train_dataset_items_are_stateless_by_index(tmp_path):
    from floodsr.data.datasets import build_dataset

    manifest = make_png_manifest(tmp_path)
    ds = build_dataset(manifest, "train", OmegaConf.create({"patch_lr": 4}), train=True, length=4, seed=7)
    a = ds[11]["lr"]
    ds[0], ds[5]
    assert torch.equal(ds[11]["lr"], a) and len(ds) == 4
    assert not torch.equal(ds[12]["lr"], a)


def test_resumed_epoch_draws_same_samples_as_uninterrupted_run(tmp_path):
    full = trainer.train(png_cfg(tmp_path, epochs=2, patch_lr=4))
    cfg = png_cfg(tmp_path, epochs=1, patch_lr=4)
    part = trainer.train(cfg)
    cfg.train.epochs, cfg.resume = 2, str(part / "checkpoints" / "last.pt")
    trainer.train(cfg)
    assert read_rows(full / "metrics.csv")[1]["train_loss"] == read_rows(part / "metrics.csv")[1]["train_loss"]


def test_resume_restores_early_stopping_counter(tmp_path):
    cfg = png_cfg(tmp_path, epochs=2, lr_schedule={"milestones": [100], "lrs": [0.0, 0.0]},
                  early_stopping={"enabled": True, "patience": 5})
    run = trainer.train(cfg)
    last = run / "checkpoints" / "last.pt"
    assert load_checkpoint(last)["extra"] == {"bad_epochs": 1}
    cfg.train.epochs, cfg.train.early_stopping.patience, cfg.resume = 10, 2, str(last)
    trainer.train(cfg)
    assert len(read_rows(run / "metrics.csv")) == 3


def test_oom_while_moving_model_to_device_gives_hint(tmp_path, monkeypatch):
    def boom(self, *a, **k):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(torch.nn.Module, "to", boom)
    with pytest.raises(RuntimeError, match="train.batch_size.*data.patch_lr.*model.filters"):
        trainer.train(png_cfg(tmp_path))
