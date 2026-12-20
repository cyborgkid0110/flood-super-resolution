import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from engine_fixtures import TINY_RCAN, make_cfg, make_grid_manifest, make_png_manifest, save_manifest
from floodsr.engine import evaluator, trainer
from floodsr.data.manifest import Manifest
from floodsr.errors import CompatibilityError
from floodsr.io.png import write_png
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


@pytest.mark.parametrize("grid", [False, True])
def test_validation_batch_size_preserves_metrics_and_output_order(tmp_path, grid, monkeypatch):
    cfg, _ = trained(tmp_path, grid=grid)
    sizes = []
    original = evaluator.forward_padded

    def record_batch(model, lr, multiple):
        sizes.append(lr.shape[0])
        return original(model, lr, multiple)

    monkeypatch.setattr(evaluator, "forward_padded", record_batch)
    ckpt = evaluator.load_checkpoint(cfg.ckpt)
    model, _ = evaluator.model_from_checkpoint(ckpt)
    normalizer = evaluator.Normalizer.from_dict(ckpt["normalizer"])
    manifest = Manifest.load(manifest_path(cfg))
    ds = evaluator.build_dataset(manifest, "val", cfg.data, train=False)
    device = torch.device("cpu")
    results = []
    for size in (1, 32):
        cfg.eval.batch_size = size
        cfg.output = str(tmp_path / str(size))
        expected_sizes = [1] * len(ds) if size == 1 else [len(ds)]
        loader = evaluator.make_eval_loader(ds, cfg, device)
        start = len(sizes)
        validation = trainer.validate(model, loader, normalizer, cfg, multiple=5, device=device, dtype=None)
        assert sizes[start:] == expected_sizes
        start = len(sizes)
        result = evaluator.evaluate(cfg)
        assert sizes[start:] == expected_sizes
        out = Path(result["out_dir"])
        results.append((validation, read_rows(out / "per_sample.csv"), read_rows(out / "summary.csv"),
                        sorted(p.name for p in (out / "figures").glob("*.png"))))
    first, batched = results
    assert batched[0] == pytest.approx(first[0], rel=1e-6, abs=1e-6)
    for expected_rows, actual_rows in zip(first[1:3], batched[1:3]):
        assert len(expected_rows) == len(actual_rows)
        for expected, actual in zip(expected_rows, actual_rows):
            assert list(actual) == list(expected)
            for key in expected:
                if key in {"index", "event", "t_index", "y0", "x0", "method", "metric", "n"}:
                    assert actual[key] == expected[key]
                else:
                    assert float(actual[key]) == pytest.approx(float(expected[key]), abs=1e-5, nan_ok=True)
    assert batched[3] == first[3]


def test_evaluate_keeps_mixed_png_sizes_in_manifest_order(tmp_path):
    cfg, run = trained(tmp_path, grid=False)
    path = manifest_path(cfg)
    manifest = Manifest.load(path)
    entries = []
    for i, size in enumerate((8, 9, 9, 8)):
        lr, hr = tmp_path / f"mixed_lr{i}.png", tmp_path / f"mixed_hr{i}.png"
        write_png(lr, np.full((3, size, size), i, dtype=np.uint8))
        write_png(hr, np.full((3, size * 2, size * 2), i, dtype=np.uint8))
        entries.append({"name": f"mixed{i}", "lr": str(lr), "hr": str(hr)})
    manifest.splits["val"] = entries
    manifest.save(path)
    cfg.eval.save_figures = 0
    evaluator.evaluate(cfg)
    per_sample = read_rows(run / "eval_val" / "per_sample.csv")
    assert [row["event"] for row in per_sample] == [f"mixed{i}" for i in range(4) for _ in range(2)]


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
    monkeypatch.setattr(evaluator, "sample_metrics", lambda *a, **k: {
        **real(*a, **k), "psnr": a[0].new_full((len(a[0]),), float("inf")),
    })
    rows = {(r["method"], r["metric"]): r for r in read_rows(_eval_out(cfg) / "summary.csv")}
    assert float(rows["sr", "psnr"]["mean"]) == 100.0 and rows["sr", "psnr"]["n"] == "2"


def _eval_out(cfg):
    from pathlib import Path

    return Path(evaluator.evaluate(cfg)["out_dir"])
