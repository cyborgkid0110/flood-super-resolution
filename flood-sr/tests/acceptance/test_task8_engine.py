import csv
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from floodsr.config import load_config
from floodsr.data.manifest import Manifest
from floodsr.data.scale import resolve_model_spec
from floodsr.engine import inference, trainer
from floodsr.engine.checkpoint import load_checkpoint, save_checkpoint
from floodsr.engine.evaluator import evaluate, make_loader
from floodsr.errors import CompatibilityError
from floodsr.io.gridnc import GridNcReader, GridNcWriter, GridSpec
from floodsr.io.png import read_png, write_png
from floodsr.models import build_model


TIMES = np.array(["2026-06-01T00:30", "2026-06-01T03:00"], dtype="datetime64[m]")


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def config(tmp_path):
    return load_config([
        "model=edsr", "model.filters=4", "model.n_resblocks=1", "data.name=qa8",
        f"paths.prepared_dir={tmp_path / 'prep'}", f"paths.runs_dir={tmp_path / 'runs'}",
        "system.device=cpu", "system.num_workers=0", "system.seed=92", "train.batch_size=1",
        "train.steps_per_epoch=2", "train.epochs=2", "train.lr_schedule.milestones=[2,3]",
        "train.lr_schedule.lrs=[0.001,0.0005,0.00025]", "train.early_stopping.enabled=false",
        "eval.save_figures=0", "infer.tile_lr=8", "infer.overlap=2",
    ])


def write_grid(path, spec, values, name="depth"):
    with GridNcWriter(path, spec, [name], TIMES) as writer:
        for index, frame in enumerate(values):
            writer.write(index, {name: frame})


def save_manifest(cfg, manifest):
    manifest.save(Path(cfg.paths.prepared_dir) / cfg.data.name / "manifest.yaml")
    return manifest


def png_manifest(tmp_path, cfg):
    rng = np.random.default_rng(15)
    samples = []
    for index in range(7):
        lr, hr = tmp_path / f"lr-{index}.png", tmp_path / f"hr-{index}.png"
        write_png(lr, rng.integers(0, 256, (3, 5, 7), dtype=np.uint8))
        write_png(hr, rng.integers(0, 256, (3, 10, 14), dtype=np.uint8))
        samples.append({"name": str(index), "lr": str(lr), "hr": str(hr)})
    return save_manifest(cfg, Manifest(
        "png", 2, 3, ["r", "g", "b"], {"kind": "png", "scale": 255.0},
        {"train": samples, "val": samples[:1]},
    ))


def grid_case(tmp_path, cfg, *, perfect=False):
    spec = GridSpec(500_000, 5_000_000, 1.0, 7, 5)
    lr = np.full((2, 5, 7), 0.5, dtype=np.float32)
    hr = np.full((2, 10, 14), 0.5, dtype=np.float32)
    if not perfect:
        hr[0] = 1.0
        hr[1] = 2.0
        hr[:, 2, 3] = np.nan
    lr_path, hr_path = tmp_path / "lr.nc", tmp_path / "hr.nc"
    write_grid(lr_path, spec, lr)
    write_grid(hr_path, spec.refine(2), hr)
    entry = {"event": "creek", "hr": str(hr_path), "lr": str(lr_path), "t_indices": [0, 1]}
    manifest = save_manifest(cfg, Manifest(
        "grid", 2, 1, ["depth"], {"kind": "depth", "scale": 4.0},
        {"train": [entry], "val": [entry]}, {"dx_hr": 0.5},
    ))
    return manifest, lr_path, spec, lr


def checkpoint(tmp_path, cfg, manifest, *, dx_hr):
    spec = resolve_model_spec(cfg.model, data_scale=2, data_channels=manifest.channels, patch_lr=None)
    model = build_model(cfg.model, spec.in_channels, spec.out_channels, spec.scale)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model=model, model_spec=spec, variables=manifest.variables,
                    normalizer=manifest.normalizer, dx_hr=dx_hr, cfg=cfg)
    cfg.ckpt = str(path)


def test_training_schedule_and_grid_checkpoint_metadata(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    manifest, *_ = grid_case(tmp_path, cfg)
    cfg.train.grad_accum = 3
    observed = []
    adam_step = torch.optim.Adam.step

    def step(optimizer, *args, **kwargs):
        observed.append(optimizer.param_groups[0]["lr"])
        return adam_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", step)
    run = trainer.train(cfg)
    assert observed == pytest.approx([0.001, 0.001, 0.0005, 0.00025])
    assert [int(row["step"]) for row in rows(run / "metrics.csv")] == [2, 4]
    for name in ["best.pt", "last.pt"]:
        payload = load_checkpoint(run / "checkpoints" / name)
        assert payload["model_spec"]["scale"] == manifest.scale
        assert payload["variables"] == manifest.variables
        assert payload["normalizer"] == manifest.normalizer
        assert payload["dx_hr"] == 0.5


def test_grad_scaler_skip_does_not_advance_optimizer_schedule(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    png_manifest(tmp_path, cfg)
    cfg.train.epochs = 1
    cfg.train.grad_accum = 2
    cfg.train.lr_schedule.milestones = [1]
    cfg.train.lr_schedule.lrs = [0.001, 0.0005]
    monkeypatch.setattr(trainer, "amp_dtype", lambda *_: torch.float16)
    masked_l1 = trainer.masked_l1
    microbatches = 0

    def overflow_first_step(pred, *args):
        nonlocal microbatches
        loss = masked_l1(pred, *args)
        if pred.requires_grad:
            microbatches += 1
            if microbatches <= 2:
                return loss * math.inf
        return loss

    monkeypatch.setattr(trainer, "masked_l1", overflow_first_step)
    real_step = torch.optim.Adam.step
    used_lrs = []

    def step(optimizer, *args, **kwargs):
        used_lrs.append(optimizer.param_groups[0]["lr"])
        return real_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", step)
    run = trainer.train(cfg)
    payload = load_checkpoint(run / "checkpoints" / "last.pt")
    assert used_lrs and used_lrs[0] == pytest.approx(0.001)
    assert payload["step"] == payload["scheduler"]["last_epoch"] == len(used_lrs)


def test_resume_keeps_early_stopping_patience(tmp_path):
    cfg = config(tmp_path)
    png_manifest(tmp_path, cfg)
    cfg.train.lr_schedule.lrs = [0.0, 0.0, 0.0]
    cfg.train.early_stopping.enabled = True
    cfg.train.early_stopping.patience = 2
    run = trainer.train(cfg)
    cfg.train.epochs = 6
    cfg.resume = str(run / "checkpoints" / "last.pt")
    trainer.train(cfg)

    assert [int(row["epoch"]) for row in rows(run / "metrics.csv")] == [1, 2, 3]


@pytest.mark.parametrize("workers", [0, 2])
def test_resume_continues_training_sample_stream(tmp_path, workers):
    cfg = config(tmp_path)
    png_manifest(tmp_path, cfg)
    cfg.system.num_workers = workers
    cfg.train.epochs = 3
    full = trainer.train(cfg)
    cfg.train.epochs = 1
    split = trainer.train(cfg)
    cfg.train.epochs = 3
    cfg.resume = str(split / "checkpoints" / "last.pt")
    assert trainer.train(cfg) == split

    full_rows, split_rows = (rows(run / "metrics.csv") for run in (full, split))
    assert [int(row["epoch"]) for row in full_rows] == [1, 2, 3]
    for run_rows in (full_rows, split_rows):
        for row in run_rows:
            assert float(row.pop("epoch_time_s")) > 0
    assert full_rows == split_rows
    for name in ("last.pt", "best.pt"):
        full_state, split_state = (
            load_checkpoint(run / "checkpoints" / name)["model"] for run in (full, split)
        )
        assert full_state.keys() == split_state.keys()
        for key, tensor in full_state.items():
            assert torch.equal(tensor, split_state[key]), (workers, name, key)


def test_model_placement_oom_emits_config_hints(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    png_manifest(tmp_path, cfg)

    class FailsOnPlacement:
        def to(self, _device):
            raise torch.cuda.OutOfMemoryError("test model placement OOM")

    monkeypatch.setattr(trainer, "build_model", lambda *args, **kwargs: FailsOnPlacement())
    with pytest.raises(RuntimeError, match=r"train\.batch_size.*data\.patch_lr.*model\.filters"):
        trainer.train(cfg)


def test_worker_loader_uses_persistent_spawn():
    loader = make_loader(torch.utils.data.TensorDataset(torch.arange(2)), 1, 2, torch.device("cpu"))
    assert loader.persistent_workers
    assert loader.multiprocessing_context.get_start_method() == "spawn"


def test_evaluator_metric_units_and_mask_for_grid_and_png(tmp_path):
    cfg = config(tmp_path)
    manifest, *_ = grid_case(tmp_path, cfg)
    checkpoint(tmp_path, cfg, manifest, dx_hr=0.5)
    cfg.output = str(tmp_path / "eval-grid")
    result = evaluate(cfg)
    assert result["n_samples"] == 2
    assert result["summary"]["sr"]["rmse"]["mean"] == pytest.approx(1.5)
    assert result["summary"]["bicubic"]["rmse"]["mean"] == pytest.approx(1.0)
    assert list(rows(Path(cfg.output) / "summary.csv")[0]) == ["method", "metric", "mean", "median", "std", "n"]
    assert {"csi", "recall_mild", "psnr", "ssim"} <= result["summary"]["sr"].keys()

    manifest = png_manifest(tmp_path, cfg)
    checkpoint(tmp_path, cfg, manifest, dx_hr=None)
    cfg.output = str(tmp_path / "eval-png")
    result = evaluate(cfg)
    assert result["summary"]["sr"].keys() == {"psnr", "ssim"}
    assert all(method in result["summary"] for method in ("sr", "bicubic"))
    target = read_png(manifest.splits["val"][0]["hr"]).astype(np.float64) / 255
    assert result["summary"]["sr"]["psnr"]["mean"] == pytest.approx(-10 * math.log10(np.mean(target**2)))


def test_evaluator_counts_perfect_psnr_samples(tmp_path):
    cfg = config(tmp_path)
    manifest, *_ = grid_case(tmp_path, cfg, perfect=True)
    checkpoint(tmp_path, cfg, manifest, dx_hr=0.5)
    cfg.output = str(tmp_path / "eval-perfect")
    result = evaluate(cfg)
    assert result["summary"]["bicubic"]["rmse"]["mean"] == 0.0
    psnr = result["summary"]["bicubic"]["psnr"]
    assert psnr["n"] == 2 and psnr["mean"] == 100.0


def test_odd_resunet_output_shape_and_finiteness():
    cfg = load_config(["model=resunet", "model.filters=4"])
    image = np.ones((1, 37, 53), dtype=np.float32)
    model = build_model(cfg.model, 1, 1, 3)
    result = inference.predict_array(
        model, image, scale=3, tile_lr=32, overlap=8, multiple=16, device=torch.device("cpu"), dtype=None
    )
    assert result.shape == (1, 111, 159)
    assert np.isfinite(result).all()


def test_grid_infer_times_geometry_and_mask_modes(tmp_path):
    cfg = config(tmp_path)
    manifest, lr_path, spec, lr = grid_case(tmp_path, cfg)
    lr[0, 1, 2] = np.nan
    lr[1, 2, 3] = np.nan
    write_grid(lr_path, spec, lr)
    checkpoint(tmp_path, cfg, manifest, dx_hr=0.5)
    cfg.input, cfg.output = str(lr_path), str(tmp_path / "sr.nc")
    inference.infer(cfg)
    with GridNcReader(cfg.output) as sr:
        assert sr.spec == spec.refine(2) and sr.variables == manifest.variables
        np.testing.assert_array_equal(sr.times, TIMES)
        for t in range(2):
            np.testing.assert_array_equal(np.isnan(sr.read(t)[0]), np.repeat(np.repeat(np.isnan(lr[t]), 2, 0), 2, 1))

    hr_mask = np.ones((2, 10, 14), dtype=np.float32)
    hr_mask[:, -2, -3] = np.nan
    mask_path = tmp_path / "hr-mask.nc"
    write_grid(mask_path, spec.refine(2), hr_mask)
    cfg.infer.hr_mask = str(mask_path)
    cfg.output = str(tmp_path / "sr-masked.nc")
    inference.infer(cfg)
    with GridNcReader(cfg.output) as sr:
        for t in range(2):
            np.testing.assert_array_equal(np.isnan(sr.read(t)[0]), np.isnan(hr_mask[t]))


@pytest.mark.parametrize("problem", ["scale", "variable", "missing_spacing"])
def test_grid_infer_rejects_mismatch_before_forward(tmp_path, monkeypatch, problem):
    cfg = config(tmp_path)
    manifest, lr_path, spec, lr = grid_case(tmp_path, cfg)
    checkpoint(tmp_path, cfg, manifest, dx_hr=None if problem == "missing_spacing" else 0.5)
    if problem in ("scale", "missing_spacing"):
        spec = GridSpec(spec.x0, spec.y_top, 2.0, spec.nx, spec.ny)
    write_grid(lr_path, spec, lr, name="velocity" if problem == "variable" else "depth")
    cfg.input, cfg.output = str(lr_path), str(tmp_path / "sr.nc")
    forward_calls = []
    predict_array = inference.predict_array

    def spy(*args, **kwargs):
        forward_calls.append(1)
        return predict_array(*args, **kwargs)

    monkeypatch.setattr(inference, "predict_array", spy)
    with pytest.raises(CompatibilityError):
        inference.infer(cfg)
    assert not forward_calls
    assert not Path(cfg.output).exists()


def test_grid_infer_does_not_overwrite_its_input(tmp_path):
    cfg = config(tmp_path)
    manifest, lr_path, *_ = grid_case(tmp_path, cfg)
    checkpoint(tmp_path, cfg, manifest, dx_hr=0.5)
    cfg.input = cfg.output = str(lr_path)
    before = lr_path.read_bytes()
    try:
        inference.infer(cfg)
    except (KeyError, ValueError, RuntimeError):
        pass
    assert lr_path.read_bytes() == before
