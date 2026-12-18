import csv

import pytest

from engine_fixtures import TINY_RCAN, make_cfg, make_grid_manifest, make_png_manifest, save_manifest
from floodsr.engine import evaluator, trainer
from floodsr.data.manifest import Manifest
from floodsr.errors import CompatibilityError
from floodsr.utils.runs import manifest_path


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def trained(tmp_path, grid):
    cfg = make_cfg(tmp_path, "tiny", TINY_RCAN, patch_lr=8 if grid else None, epochs=1)
    save_manifest(cfg, make_grid_manifest(tmp_path) if grid else make_png_manifest(tmp_path))
    run = trainer.train(cfg)
    cfg.ckpt = str(run / "checkpoints" / "best.pt")
    return cfg, run


def test_evaluate_outputs_png(tmp_path):
    cfg, run = trained(tmp_path, grid=False)
    result = evaluator.evaluate(cfg)
    out = run / "eval_val"
    summary = read_rows(out / "summary.csv")
    assert {(r["method"], r["metric"]) for r in summary} == {(m, k) for m in ("sr", "bicubic") for k in ("psnr", "ssim")}
    assert set(summary[0]) == {"method", "metric", "mean", "median", "std", "n"}
    per = read_rows(out / "per_sample.csv")
    assert len(per) == 2 * 2 and {r["method"] for r in per} == {"sr", "bicubic"}
    assert len(list((out / "figures").glob("*.png"))) == 2
    assert result["summary"]["sr"]["psnr"]["n"] == 2 and result["out_dir"] == str(out)


def test_evaluate_outputs_grid(tmp_path):
    cfg, run = trained(tmp_path, grid=True)
    evaluator.evaluate(cfg)
    metrics = {r["metric"] for r in read_rows(run / "eval_val" / "summary.csv")}
    assert metrics == {"psnr", "ssim", "rmse", "csi", "recall_non", "recall_mild", "recall_severe"}


def test_bicubic_matches_interpolate(tmp_path):
    import torch
    import torch.nn.functional as F

    lr = torch.rand(1, 1, 6, 6)
    assert torch.equal(evaluator.bicubic(lr, 3), F.interpolate(lr, scale_factor=3, mode="bicubic", align_corners=False))


def test_evaluate_rejects_other_manifest(tmp_path):
    cfg, run = trained(tmp_path, grid=False)
    other = make_cfg(tmp_path, "grid_tiny", TINY_RCAN, patch_lr=8)
    save_manifest(other, make_grid_manifest(tmp_path))
    other.ckpt = cfg.ckpt
    with pytest.raises(CompatibilityError):
        evaluator.evaluate(other)


def test_evaluate_rejects_other_normalizer(tmp_path):
    cfg, run = trained(tmp_path, grid=True)
    path = manifest_path(cfg)
    manifest = Manifest.load(path)
    manifest.normalizer = {"kind": "depth", "scale": 7.0}
    manifest.save(path)
    with pytest.raises(CompatibilityError, match="normalizer"):
        evaluator.evaluate(cfg)


def test_stats_cap_psnr_and_count_every_sample():
    stats = evaluator._stats("psnr", [float("inf"), 20.0, float("nan")])
    assert stats["mean"] == pytest.approx(60.0) and stats["median"] == pytest.approx(60.0) and stats["n"] == 3
    other = evaluator._stats("rmse", [1.0, 3.0])
    assert other["mean"] == 2.0 and other["n"] == 2


def test_summary_counts_perfect_samples(tmp_path, monkeypatch):
    cfg, run = trained(tmp_path, grid=False)
    real = evaluator.sample_metrics
    monkeypatch.setattr(evaluator, "sample_metrics", lambda *a, **k: {**real(*a, **k), "psnr": float("inf")})
    rows = {(r["method"], r["metric"]): r for r in read_rows(_eval_out(cfg) / "summary.csv")}
    assert float(rows["sr", "psnr"]["mean"]) == 100.0 and rows["sr", "psnr"]["n"] == "2"


def _eval_out(cfg):
    from pathlib import Path

    return Path(evaluator.evaluate(cfg)["out_dir"])
