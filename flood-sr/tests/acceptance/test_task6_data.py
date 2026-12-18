import multiprocessing
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from floodsr.data.datasets import build_dataset
from floodsr.data.manifest import Manifest
from floodsr.data.prepare import prepare
from floodsr.data.sampling import fixed_tiles, random_tile
from floodsr.errors import DataPrepError, ScaleMismatchError
from floodsr.io.gridnc import GridNcWriter, GridSpec
from floodsr.io.png import write_png


SCALE = 3
PATCH = 3
TIMES = np.arange("2026-06-01T00", "2026-06-01T03", dtype="datetime64[h]")


def block_mean(image):
    height, width = image.shape
    return image.reshape(height // SCALE, SCALE, width // SCALE, SCALE).mean(axis=(1, 3))


def make_grids(tmp_path, lr, hr, hr_times=TIMES):
    grid = GridSpec(500_000, 5_000_000, 1.5, lr.shape[2], lr.shape[1], "EPSG:32615")
    paths = {"lr": tmp_path / "lr.nc", "hr": tmp_path / "hr.nc"}
    for path, spec, values, times in [
        (paths["lr"], grid, lr, TIMES),
        (paths["hr"], grid.refine(SCALE), hr, hr_times),
    ]:
        with GridNcWriter(path, spec, ["depth"], times) as writer:
            for t, image in enumerate(values):
                writer.write(t, {"depth": image})
    entry = {"event": "estuary", **{name: str(path) for name, path in paths.items()}, "t_indices": [0, 1, 2]}
    manifest = Manifest("grid", SCALE, 1, ["depth"], {"kind": "depth", "scale": 2.0}, {"train": [entry], "val": [entry]})
    path = tmp_path / "manifest.yaml"
    manifest.save(path)
    loaded = Manifest.load(path)
    assert loaded == manifest
    return loaded


def grid_arrays():
    y, x = np.indices((7 * SCALE, 8 * SCALE), dtype=np.float32)
    hr = np.stack([(x + y + 1) / 8 + t for t in range(len(TIMES))])
    hr[:, : 2 * SCALE, : 3 * SCALE] = np.nan
    hr[:, -1, -1] = np.nan
    return np.stack([block_mean(image) for image in hr]), hr


def assert_grid_item(item, source_hr):
    meta = item["meta"]
    y, x = meta["y0"] * SCALE, meta["x0"] * SCALE
    raw = source_hr[meta["t_index"], y : y + PATCH * SCALE, x : x + PATCH * SCALE]
    valid = ~np.isnan(raw)
    lr, hr, mask = (item[key][0].numpy() for key in ("lr", "hr", "mask"))
    np.testing.assert_array_equal(mask, valid)
    assert np.isfinite(lr).all() and np.isfinite(hr).all()
    np.testing.assert_array_equal(hr[~valid], 0)
    complete = block_mean(mask) == 1
    np.testing.assert_allclose(block_mean(hr)[complete], lr[complete], rtol=0, atol=1e-6)


@pytest.mark.parametrize("context", ["fork", "spawn"])
def test_grid_alignment_masks_repeat_and_survive_two_workers(tmp_path, context):
    if context not in multiprocessing.get_all_start_methods():
        pytest.skip(f"{context} is unavailable on this platform")
    lr, hr = grid_arrays()
    manifest = make_grids(tmp_path, lr, hr)
    data_cfg = {"patch_lr": PATCH, "sampling": {"min_valid_frac": 0.75, "min_wet_frac": 0.75}}
    validation = build_dataset(manifest, "val", data_cfg, train=False)
    expected = [(item["meta"]["t_index"], item["meta"]["y0"], item["meta"]["x0"]) for item in validation]
    assert len(expected) > 0
    assert {(y, x) for _, y, x in expected} == set(fixed_tiles(7, 8, PATCH))

    for item in validation:
        assert_grid_item(item, hr)
        assert item["mask"].any()
    actual = []
    loader = DataLoader(
        validation, batch_size=None, num_workers=2, multiprocessing_context=context, timeout=20
    )
    for item in loader:
        assert_grid_item(item, hr)
        actual.append(tuple(item["meta"][key] for key in ("t_index", "y0", "x0")))
    assert actual == expected

    train = build_dataset(manifest, "train", data_cfg, train=True, length=12)
    for index in range(len(train)):
        item = train[index]
        assert_grid_item(item, hr)
        t, y, x = (item["meta"][key] for key in ("t_index", "y0", "x0"))
        raw_lr = lr[t, y : y + PATCH, x : x + PATCH]
        assert np.isfinite(raw_lr).mean() >= 0.75
        assert (raw_lr > 0.01).mean() >= 0.75


def test_random_tile_respects_both_thresholds_and_reports_no_candidate():
    valid = np.zeros((11, 13), dtype=bool)
    valid[5:10, 6:12] = True
    wet = np.zeros_like(valid)
    wet[7:10, 9:12] = True
    rng = np.random.default_rng(451)

    for _ in range(15):
        y, x = random_tile(rng, valid, PATCH, 1.0, wet, 2 / 3)
        assert valid[y : y + PATCH, x : x + PATCH].all()
        assert wet[y : y + PATCH, x : x + PATCH].sum() >= 6
    assert random_tile(rng, valid, PATCH, 1.0, np.zeros_like(wet), 0.5) is None


def test_training_does_not_relax_configured_wet_fraction(tmp_path):
    lr = np.zeros((len(TIMES), 7, 8), dtype=np.float32)
    hr = np.repeat(np.repeat(lr, SCALE, axis=1), SCALE, axis=2)
    manifest = make_grids(tmp_path, lr, hr)
    cfg = {"patch_lr": PATCH, "sampling": {"min_valid_frac": 1.0, "min_wet_frac": 0.5}}
    with pytest.raises(DataPrepError):
        dataset = build_dataset(manifest, "train", cfg, train=True, length=1)
        dataset[0]


def test_eval_skips_tile_with_all_nan_hr_even_when_lr_is_valid(tmp_path):
    lr = np.ones((len(TIMES), 7, 8), dtype=np.float32)
    hr = np.repeat(np.repeat(lr, SCALE, axis=1), SCALE, axis=2)
    hr[:, : PATCH * SCALE, : PATCH * SCALE] = np.nan
    manifest = make_grids(tmp_path, lr, hr)
    dataset = build_dataset(manifest, "val", {"patch_lr": PATCH}, train=False)

    assert len(dataset) > 0
    for item in dataset:
        assert item["mask"].any(), item["meta"]


def test_grid_dataset_rejects_shifted_hr_times(tmp_path):
    lr, hr = grid_arrays()
    manifest = make_grids(tmp_path, lr, hr, TIMES + np.timedelta64(2, "h"))

    with pytest.raises(DataPrepError, match="estuary"):
        build_dataset(manifest, "val", {"patch_lr": PATCH}, train=False)


def make_png_config(tmp_path):
    raw = np.arange(3 * 7 * 8, dtype=np.uint8).reshape(3, 7, 8)
    for name in ["north.png", "south.png", "east.png", "west.png"]:
        write_png(tmp_path / "lr" / name, raw)
        write_png(tmp_path / "hr" / name, np.repeat(np.repeat(raw, SCALE, axis=1), SCALE, axis=2))
    write_png(tmp_path / "lr" / "unmatched.png", raw)
    cfg = OmegaConf.create(
        {
            "paths": {"prepared_dir": str(tmp_path / "prepared")},
            "data": {
                "name": "synthetic_png",
                "source": "png",
                "hr_dir": str(tmp_path / "hr"),
                "lr_dir": str(tmp_path / "lr"),
                "split": {"mode": "random", "counts": {"train": 3, "val": 1}, "seed": 42},
                "patch_lr": None,
            },
        }
    )
    return cfg


def test_png_prepare_idempotence_and_crop_contents(tmp_path):
    cfg = make_png_config(tmp_path)
    path = prepare(cfg)
    original = path.read_bytes()
    manifest = Manifest.load(path)
    assert manifest.scale == SCALE and manifest.meta["unmatched_lr"] == ["unmatched.png"]
    assert {key: len(entries) for key, entries in manifest.splits.items()} == {"train": 3, "val": 1}
    assert prepare(cfg) == path and path.read_bytes() == original

    whole = build_dataset(manifest, "val", cfg.data, train=False)[0]
    assert whole["lr"].shape == (3, 7, 8) and whole["hr"].shape == (3, 21, 24)
    cfg.data.patch_lr = PATCH
    patches = build_dataset(manifest, "val", cfg.data, train=False)
    assert len(patches) == len(fixed_tiles(7, 8, PATCH))
    for item in patches:
        y, x = item["meta"]["y0"], item["meta"]["x0"]
        torch.testing.assert_close(item["lr"], whole["lr"][:, y : y + PATCH, x : x + PATCH])
        torch.testing.assert_close(
            item["hr"], whole["hr"][:, y * SCALE : (y + PATCH) * SCALE, x * SCALE : (x + PATCH) * SCALE]
        )
        assert item["mask"].all()


def test_png_prepare_names_inconsistent_pair(tmp_path):
    cfg = make_png_config(tmp_path)
    write_png(Path(cfg.data.lr_dir) / "north.png", np.zeros((3, 6, 6), dtype=np.uint8))

    with pytest.raises(ScaleMismatchError, match=r"north\.png"):
        prepare(cfg)
