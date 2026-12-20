"""Task F6 acceptance: batched torch metrics and validation vs the legacy numpy/skimage oracle."""
import csv
import math
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

import metrics_oracle as oracle
from engine_fixtures import TINY_RCAN, make_cfg, make_grid_manifest, make_png_manifest, save_manifest
from floodsr import metrics
from floodsr.config import CONFIG_DIR, load_config
from floodsr.data.transforms import Normalizer
from floodsr.engine import evaluator, trainer
from floodsr.losses import masked_l1

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
OPTS = dict(data_range=1.0, physical=True, wet_threshold=0.15, bounds=(0.15, 0.30))
PACKAGE = Path(metrics.__file__).parent


def _tile(rng, h, w, c, kind):
    pred = rng.uniform(0, 1, (c, h, w)).astype(np.float32)
    target = rng.uniform(0, 1, (c, h, w)).astype(np.float32)
    mask = np.ones((1, h, w), dtype=bool)
    if kind == "nan_border":
        mask[:, :2] = mask[:, -2:] = False
        mask[:, :, :1] = False
    elif kind == "all_dry":
        pred[:] = target[:] = 0
    elif kind == "all_masked":
        mask[:] = False
    elif kind == "perfect":
        pred = target.copy()
    elif kind == "near_constant":
        target[:] = 0.5 + 1e-4 * target
        pred = target + 1e-5 * pred
    elif kind == "single_valid":
        mask[:] = False
        mask[:, h // 2, w // 2] = True
    elif kind == "blob":
        yy, xx = np.mgrid[:h, :w]
        mask[0] = (yy - h / 2) ** 2 + (xx - w / 2) ** 2 < (min(h, w) / 2.5) ** 2
    full = np.broadcast_to(mask, pred.shape)
    pred[~full] = target[~full] = np.nan
    return pred, target, mask


SHAPES = [(1, 5, 1), (2, 2, 1), (3, 3, 3), (5, 4, 2), (7, 7, 1), (8, 11, 3), (16, 16, 1), (64, 64, 1), (256, 256, 1)]
KINDS = ["random", "nan_border", "all_dry", "all_masked", "perfect", "near_constant", "single_valid", "blob"]


def _assert_matches(actual, i, expected):
    assert np.isnan(actual["ssim"][i].item()) == np.isnan(expected["ssim"])
    np.testing.assert_allclose(actual["ssim"][i].item(), expected["ssim"], rtol=0, atol=1e-5)
    p_a, p_e = actual["psnr"][i].item(), expected["psnr"]
    assert (math.isnan(p_a), math.isinf(p_a) and p_a > 0) == (math.isnan(p_e), math.isinf(p_e) and p_e > 0)
    if math.isfinite(p_e):
        assert abs(p_a - p_e) <= 1e-4
    np.testing.assert_allclose(actual["rmse"][i].item(), expected["rmse"], rtol=1e-6, atol=0)
    for name in ("csi", "recall_non", "recall_mild", "recall_severe"):
        np.testing.assert_equal(actual[name][i].item(), expected[name])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("h,w,c", SHAPES)
def test_batched_metrics_equal_oracle_for_every_edge_kind(h, w, c, device):
    rng = np.random.default_rng(h * 1000 + w)
    tiles = [_tile(rng, h, w, c, k) for k in KINDS]
    pred, target, mask = (np.stack(x) for x in zip(*tiles))
    tensors = [torch.from_numpy(x).to(device) for x in (pred, target, mask)]
    actual = metrics.compute_metrics(*tensors, **OPTS)
    confusion = metrics.depth_confusion(*tensors).cpu().numpy()
    for i, kind in enumerate(KINDS):
        expected = oracle.compute_metrics(*tiles[i], **OPTS)
        _assert_matches(actual, i, expected)
        np.testing.assert_array_equal(confusion[i], oracle.depth_confusion(*tiles[i]), err_msg=kind)


@pytest.mark.parametrize("data_range", [1.6432571411132812, 255.0])
def test_non_unit_data_range_and_non_physical_mode(data_range):
    rng = np.random.default_rng(3)
    tiles = [_tile(rng, 32, 32, 3, k) for k in ("random", "blob", "near_constant")]
    pred, target, mask = (np.stack(x) for x in zip(*tiles))
    pred, target = pred * data_range, target * data_range
    opts = dict(data_range=data_range, physical=False, wet_threshold=0.15, bounds=(0.15, 0.30))
    actual = metrics.compute_metrics(*(torch.from_numpy(x) for x in (pred, target, mask)), **opts)
    assert set(actual) == {"psnr", "ssim"}
    for i in range(3):
        expected = oracle.compute_metrics(pred[i], target[i], mask[i], **opts)
        np.testing.assert_allclose(actual["ssim"][i].item(), expected["ssim"], rtol=0, atol=1e-5)
        assert abs(actual["psnr"][i].item() - expected["psnr"]) <= 1e-4


def test_sample_result_does_not_depend_on_batch_neighbours():
    rng = np.random.default_rng(5)
    tiles = [_tile(rng, 24, 24, 1, k) for k in KINDS]
    pred, target, mask = (torch.from_numpy(np.stack(x)) for x in zip(*tiles))
    batch = metrics.compute_metrics(pred, target, mask, **OPTS)
    for i in range(len(KINDS)):
        solo = metrics.compute_metrics(pred[i : i + 1], target[i : i + 1], mask[i : i + 1], **OPTS)
        for name in batch:
            np.testing.assert_allclose(batch[name][i].item(), solo[name][0].item(), rtol=1e-12, atol=1e-12, equal_nan=True)


def test_psnr_inf_when_perfect_nan_when_nothing_valid():
    rng = np.random.default_rng(1)
    tiles = [_tile(rng, 16, 16, 1, k) for k in ("perfect", "all_masked")]
    out = metrics.compute_metrics(*(torch.from_numpy(np.stack(x)) for x in zip(*tiles)), **OPTS)
    assert out["psnr"][0].item() == math.inf and out["rmse"][0].item() == 0
    assert all(math.isnan(out[k][1].item()) for k in out)


class _Up(nn.Module):
    """Stand-in model: bilinear x2 plus a fixed per-model offset so errors are non-zero."""

    scale = 2

    def __init__(self):
        super().__init__()
        self.shift = nn.Parameter(torch.tensor(0.01))

    def forward(self, x):
        return nn.functional.interpolate(x, scale_factor=2, mode="bilinear") + self.shift


class _Tiles(Dataset):
    def __init__(self, n=11):
        rng = np.random.default_rng(9)
        self.items = []
        for i in range(n):
            lr = rng.uniform(0, 1, (1, 8, 8)).astype(np.float32)
            hr = nn.functional.interpolate(torch.from_numpy(lr)[None], scale_factor=2, mode="bilinear")[0].numpy()
            mask = np.ones((1, 16, 16), dtype=np.float32)
            if i % 3 == 1:
                mask[:, :9] = 0
            if i == 4:
                mask[:] = 0
            hr = hr + (0.0 if i == 6 else 0.05 * rng.standard_normal(hr.shape).astype(np.float32))
            self.items.append({"lr": torch.from_numpy(lr), "hr": torch.from_numpy(hr * mask),
                               "mask": torch.from_numpy(mask), "meta": {"event": f"e{i}", "t_index": i}})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def _legacy_validate(model, ds, normalizer, cfg):
    """The pre-F6 trainer.validate loop, per tile, with the numpy oracle metrics."""
    loss_sum = count = 0.0
    psnr, ssim = [], []
    model.eval()
    with torch.no_grad():
        for item in ds.items:
            sr = model(item["lr"][None])[0]
            mask = item["mask"][None]
            n = float(mask.sum()) * item["hr"].shape[0]
            loss_sum += float(masked_l1(sr[None], item["hr"][None], mask)) * n
            count += n
            m = oracle.compute_metrics(
                normalizer.denormalize(sr.numpy()), normalizer.denormalize(item["hr"].numpy()), item["mask"].numpy(),
                data_range=normalizer.scale, physical=True, wet_threshold=float(cfg.eval.wet_threshold),
                bounds=tuple(float(b) for b in cfg.eval.depth_classes),
            )
            psnr.append(min(m["psnr"], evaluator.PSNR_CAP))
            ssim.append(m["ssim"])
    mean = lambda v: float(np.mean([x for x in v if math.isfinite(x)]))
    return {"loss": loss_sum / count, "psnr": mean(psnr), "ssim": mean(ssim)}


@pytest.mark.parametrize("batch", [1, 4, 32])
def test_trainer_validate_matches_legacy_per_tile_loop(batch):
    cfg = load_config(["model=resunet"], CONFIG_DIR)
    cfg.eval.batch_size = batch
    cfg.system.num_workers = 0
    normalizer = Normalizer(kind="depth", scale=1.6432571411132812)
    ds, model = _Tiles(), _Up()
    expected = _legacy_validate(model, ds, normalizer, cfg)
    loader = evaluator.make_eval_loader(ds, cfg, torch.device("cpu"))
    actual = trainer.validate(model, loader, normalizer, cfg, multiple=1, device=torch.device("cpu"), dtype=None)
    assert set(actual) == {"loss", "psnr", "ssim"}
    assert actual["loss"] == pytest.approx(expected["loss"], rel=1e-6)
    assert actual["psnr"] == pytest.approx(expected["psnr"], abs=1e-4)
    assert actual["ssim"] == pytest.approx(expected["ssim"], abs=1e-5)


def test_validate_moves_only_scalars_to_cpu_per_batch(monkeypatch):
    cfg = load_config(["model=resunet"], CONFIG_DIR)
    cfg.eval.batch_size, cfg.system.num_workers = 4, 0
    calls = []
    real = torch.Tensor.cpu
    monkeypatch.setattr(torch.Tensor, "cpu", lambda self: (calls.append(tuple(self.shape)), real(self))[1])
    loader = evaluator.make_eval_loader(_Tiles(12), cfg, torch.device("cpu"))
    trainer.validate(_Up(), loader, Normalizer("depth", 1.6), cfg, multiple=1, device=torch.device("cpu"), dtype=None)
    assert len(calls) <= 3 and all(len(s) <= 2 for s in calls), calls


def test_base_config_default_and_no_legacy_cpu_metrics_in_package():
    assert load_config([], CONFIG_DIR).eval.batch_size == 32
    sources = {p: p.read_text() for p in PACKAGE.rglob("*.py")}
    assert not [p.name for p, s in sources.items() if re.search(r"skimage|scipy\.ndimage", s)]
    assert not [p.name for p, s in sources.items() if re.search(r"\bdef (psnr|ssim|rmse|csi)\(", s)]


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("grid", [False, True])
def test_evaluate_outputs_same_at_batch_1_and_32(tmp_path, grid):
    cfg = make_cfg(tmp_path, "tiny", TINY_RCAN, patch_lr=8 if grid else None, epochs=1)
    save_manifest(cfg, make_grid_manifest(tmp_path) if grid else make_png_manifest(tmp_path))
    cfg.ckpt = str(trainer.train(cfg) / "checkpoints" / "best.pt")
    outs = {}
    for size in (1, 32):
        cfg.eval.batch_size, cfg.output = size, str(tmp_path / f"out{size}")
        outs[size] = Path(evaluator.evaluate(cfg)["out_dir"])
    for name, key in (("per_sample.csv", ("index", "event", "method")), ("summary.csv", ("method", "metric"))):
        a, b = _read(outs[1] / name), _read(outs[32] / name)
        assert [tuple(r[k] for k in key) for r in a] == [tuple(r[k] for k in key) for r in b]
        assert list(a[0]) == list(b[0])
        for ra, rb in zip(a, b):
            for k in ra:
                if k not in ("index", "event", "t_index", "y0", "x0", "method", "metric", "n"):
                    assert float(ra[k]) == pytest.approx(float(rb[k]), abs=1e-5, nan_ok=True)
                else:
                    assert ra[k] == rb[k]
    assert list(_read(outs[1] / "per_sample.csv")[0]) == (
        ["index", "event", "t_index", "y0", "x0", "method", "psnr", "ssim"]
        + ([] if not grid else ["rmse", "csi", "recall_non", "recall_mild", "recall_severe"])
    )
    assert sorted(p.name for p in (outs[1] / "figures").glob("*.png")) == sorted(p.name for p in (outs[32] / "figures").glob("*.png"))
    assert list(_read(outs[32] / "summary.csv")[0]) == ["method", "metric", "mean", "median", "std", "n"]
