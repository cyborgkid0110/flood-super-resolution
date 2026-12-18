import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from floodsr.data.datasets import GridPairDataset, PngPairDataset, build_dataset
from floodsr.data.manifest import Manifest
from floodsr.errors import DataPrepError
from floodsr.io.gridnc import GridNcWriter, GridSpec
from floodsr.io.png import write_png

SCALE = 4
DEPTH_SCALE = 2.0


def make_png_manifest(tmp_path, n=3, hr=32, lr=8):
    rng = np.random.default_rng(0)
    entries = []
    for i in range(n):
        hr_path, lr_path = tmp_path / f"hr{i}.png", tmp_path / f"lr{i}.png"
        write_png(hr_path, rng.integers(0, 256, (3, hr, hr), dtype=np.uint8))
        write_png(lr_path, rng.integers(0, 256, (3, lr, lr), dtype=np.uint8))
        entries.append({"name": f"{i}", "hr": str(hr_path), "lr": str(lr_path)})
    return Manifest(
        source="png",
        scale=hr // lr,
        channels=3,
        variables=["r", "g", "b"],
        normalizer={"kind": "png", "scale": 255.0},
        splits={"train": entries, "val": entries[:2]},
        meta={},
    )


def make_grid_manifest(tmp_path, ny_lr=16, nx_lr=12, nt=3, events=("a", "b"), hole=False, hr_hole=False, hr_time_shift=False):
    rng = np.random.default_rng(3)
    ny, nx = ny_lr * SCALE, nx_lr * SCALE
    yy, xx = np.mgrid[0:ny, 0:nx]
    outside = (yy - ny / 2) ** 2 + (xx - nx / 2) ** 2 > (0.45 * min(ny, nx)) ** 2
    outside[:5, :7] = True
    if hole:
        outside[: 8 * SCALE, : 8 * SCALE] = True
    times = np.array([np.datetime64("2020-01-01T00:00:00") + np.timedelta64(i, "h") for i in range(nt)])
    spec_hr = GridSpec(0.0, float(ny), 1.0, nx, ny)
    spec_lr = spec_hr.coarsen(SCALE)
    entries, hr_arrays = [], {}
    for ev in events:
        hr = rng.uniform(0.0, 1.5, (nt, ny, nx)).astype(np.float32)
        hr[:, outside] = np.nan
        blocks = hr.reshape(nt, ny_lr, SCALE, nx_lr, SCALE)
        lr = blocks.mean(axis=(2, 4)).astype(np.float32)
        if hr_hole:
            hr[:, : 8 * SCALE, : 8 * SCALE] = np.nan
        hr_path, lr_path = tmp_path / ev / "hr.nc", tmp_path / ev / "lr.nc"
        hr_times = times + np.timedelta64(1, "m") if hr_time_shift else times
        for path, spec, data, tt in ((hr_path, spec_hr, hr, hr_times), (lr_path, spec_lr, lr, times)):
            with GridNcWriter(path, spec, ["depth"], tt, {}) as w:
                for t in range(nt):
                    w.write(t, {"depth": data[t]})
        hr_arrays[ev] = hr
        entries.append({"event": ev, "hr": str(hr_path), "lr": str(lr_path), "t_indices": list(range(nt))})
    manifest = Manifest(
        source="grid",
        scale=SCALE,
        channels=1,
        variables=["depth"],
        normalizer={"kind": "depth", "scale": DEPTH_SCALE},
        splits={"train": entries, "val": entries[:1]},
        meta={},
    )
    return manifest, hr_arrays


def grid_cfg(patch_lr=8, **sampling):
    s = {"min_valid_frac": 0.5, "min_wet_frac": 0.0, "wet_threshold": 0.01}
    s.update(sampling)
    return OmegaConf.create({"patch_lr": patch_lr, "sampling": s})


def avgpool(x, k):
    c, h, w = x.shape
    return x.reshape(c, h // k, k, w // k, k).mean(axis=(2, 4))


def test_png_dataset_item(tmp_path):
    m = make_png_manifest(tmp_path)
    ds = PngPairDataset(m, "train", OmegaConf.create({"patch_lr": None}), train=False, length=None)
    assert (ds.channels, ds.scale, ds.variables) == (3, 4, ["r", "g", "b"])
    assert ds.normalizer.kind == "png"
    item = ds[0]
    assert item["lr"].shape == (3, 8, 8) and item["hr"].shape == (3, 32, 32)
    assert item["mask"].shape == (1, 32, 32) and bool((item["mask"] == 1).all())
    for k in ("lr", "hr"):
        assert item[k].dtype == torch.float32
        assert 0.0 <= float(item[k].min()) and float(item[k].max()) <= 1.0
    assert item["meta"]["scale"] == 4


def test_png_dataset_train_length_and_patch(tmp_path):
    m = make_png_manifest(tmp_path)
    ds = PngPairDataset(m, "train", OmegaConf.create({"patch_lr": 4}), train=True, length=10)
    assert len(ds) == 10
    item = ds[3]
    assert item["lr"].shape == (3, 4, 4) and item["hr"].shape == (3, 16, 16)
    assert item["meta"]["y0"] * 4 + 16 <= 32


def test_png_dataset_eval_tiles(tmp_path):
    m = make_png_manifest(tmp_path)
    ds = PngPairDataset(m, "val", OmegaConf.create({"patch_lr": 4}), train=False, length=None)
    assert len(ds) == 2 * 4
    whole = PngPairDataset(m, "val", OmegaConf.create({"patch_lr": None}), train=False, length=None)
    assert len(whole) == 2


def test_png_dataset_colormap_depth(tmp_path):
    m = make_png_manifest(tmp_path)
    m.channels, m.variables = 1, ["depth"]
    m.normalizer = {"kind": "depth", "scale": 2.0}
    m.meta = {"colormap": {"name": "turbo", "vmin": 0.0, "vmax": 2.0}}
    item = PngPairDataset(m, "val", OmegaConf.create({"patch_lr": None}), train=False, length=None)[0]
    assert item["lr"].shape == (1, 8, 8) and item["hr"].shape == (1, 32, 32)
    assert 0.0 <= float(item["hr"].min()) and float(item["hr"].max()) <= 1.0 + 1e-6


def test_grid_dataset_item_alignment(tmp_path):
    m, hr_arrays = make_grid_manifest(tmp_path)
    ds = GridPairDataset(m, "train", grid_cfg(), train=True, length=40)
    assert len(ds) == 40
    assert (ds.channels, ds.scale, ds.variables) == (1, SCALE, ["depth"])
    for i in range(40):
        item = ds[i]
        lr, hr, mask = item["lr"].numpy(), item["hr"].numpy(), item["mask"].numpy()
        assert lr.shape == (1, 8, 8) and hr.shape == (1, 32, 32) and mask.shape == (1, 32, 32)
        assert not np.isnan(lr).any() and not np.isnan(hr).any()
        meta = item["meta"]
        raw = hr_arrays[meta["event"]][meta["t_index"], meta["y0"] * SCALE :, meta["x0"] * SCALE :][:32, :32]
        np.testing.assert_array_equal(mask[0] == 0, np.isnan(raw))
        full = avgpool(mask, SCALE)[0] == 1.0
        pooled = avgpool(hr * mask, SCALE)[0]
        np.testing.assert_allclose(pooled[full], lr[0][full], atol=1e-5)
        assert full.any()


def test_grid_dataset_eval_deterministic(tmp_path):
    m, _ = make_grid_manifest(tmp_path)
    cfg = grid_cfg()
    a = GridPairDataset(m, "train", cfg, train=False, length=None)
    b = GridPairDataset(m, "train", cfg, train=False, length=None)
    assert len(a) == len(b) > 0
    for i in range(len(a)):
        ia, ib = a[i], b[i]
        assert torch.equal(ia["lr"], ib["lr"]) and torch.equal(ia["hr"], ib["hr"]) and torch.equal(ia["mask"], ib["mask"])
        assert ia["meta"] == ib["meta"]
    assert [a[i]["meta"] for i in range(len(a))] == [a[i]["meta"] for i in range(len(a))]


def test_grid_dataset_eval_skips_all_nan_tiles(tmp_path):
    m, _ = make_grid_manifest(tmp_path, events=("a",), hole=True)
    ds = GridPairDataset(m, "val", grid_cfg(), train=False, length=None)
    assert len(ds) == 3 * 3
    for i in range(len(ds)):
        assert float(ds[i]["mask"].sum()) > 0


def test_grid_dataset_train_respects_valid_frac(tmp_path):
    m, _ = make_grid_manifest(tmp_path)
    ds = GridPairDataset(m, "train", grid_cfg(min_valid_frac=0.9), train=True, length=30)
    for i in range(30):
        assert float(ds[i]["mask"].mean()) >= 0.85


def test_grid_dataset_whole_image(tmp_path):
    m, _ = make_grid_manifest(tmp_path)
    ds = GridPairDataset(m, "val", grid_cfg(patch_lr=None), train=False, length=None)
    assert len(ds) == 3
    assert ds[0]["lr"].shape == (1, 16, 12) and ds[0]["hr"].shape == (1, 64, 48)


def test_grid_dataset_rejects_misaligned_pair(tmp_path):
    m, _ = make_grid_manifest(tmp_path)
    m.scale = 2
    with pytest.raises(Exception, match="scale"):
        GridPairDataset(m, "train", grid_cfg(), train=True, length=4)


def test_dataloader_workers(tmp_path):
    m, _ = make_grid_manifest(tmp_path)
    ds = build_dataset(m, "train", grid_cfg(), train=True, length=16)
    loader = DataLoader(ds, batch_size=4, num_workers=2)
    batches = list(loader)
    assert len(batches) == 4
    assert batches[0]["lr"].shape == (4, 1, 8, 8) and batches[0]["hr"].shape == (4, 1, 32, 32)
    coords = {(int(y), int(x)) for b in batches for y, x in zip(b["meta"]["y0"], b["meta"]["x0"])}
    assert len(coords) > 1

    ev = DataLoader(build_dataset(m, "val", grid_cfg(), train=False), batch_size=4, num_workers=2)
    assert sum(len(b["lr"]) for b in ev) == len(ev.dataset)


def test_build_dataset_dispatch(tmp_path):
    pm = make_png_manifest(tmp_path)
    assert isinstance(build_dataset(pm, "val", OmegaConf.create({"patch_lr": None}), train=False), PngPairDataset)
    gm, _ = make_grid_manifest(tmp_path / "g")
    assert isinstance(build_dataset(gm, "val", grid_cfg(), train=False), GridPairDataset)
    gm.source = "dflowfm"
    with pytest.raises(KeyError, match="dflowfm"):
        build_dataset(gm, "val", grid_cfg(), train=False)


def test_grid_dataset_rejects_shifted_times(tmp_path):
    m, _ = make_grid_manifest(tmp_path, events=("a",), hr_time_shift=True)
    with pytest.raises(DataPrepError, match="a.*index 0"):
        GridPairDataset(m, "train", grid_cfg(), train=True, length=4)


def test_grid_dataset_eval_skips_all_nan_hr_tiles(tmp_path):
    m, _ = make_grid_manifest(tmp_path, events=("a",), hr_hole=True)
    ds = GridPairDataset(m, "val", grid_cfg(), train=False, length=None)
    assert len(ds) == 3 * 3
    for i in range(len(ds)):
        assert float(ds[i]["mask"].sum()) > 0


def test_grid_dataset_train_never_relaxes_wet_filter(tmp_path):
    m, _ = make_grid_manifest(tmp_path)
    cfg = grid_cfg(min_wet_frac=0.5, wet_threshold=100.0)
    ds = GridPairDataset(m, "train", cfg, train=True, length=4)
    with pytest.raises(DataPrepError, match="min_wet_frac"):
        ds[0]


def test_grid_dataset_train_all_nan_hr_tiles_never_drawn(tmp_path):
    m, _ = make_grid_manifest(tmp_path, events=("a",), hr_hole=True)
    ds = GridPairDataset(m, "train", grid_cfg(min_valid_frac=0.0), train=True, length=60)
    assert all(float(ds[i]["mask"].sum()) > 0 for i in range(60))


@pytest.mark.parametrize("context", [None, "spawn"])
def test_dataloader_after_parent_read(tmp_path, context):
    m, _ = make_grid_manifest(tmp_path)
    ds = GridPairDataset(m, "train", grid_cfg(), train=True, length=8)
    ds[0]
    kwargs = {"multiprocessing_context": context, "persistent_workers": True} if context else {}
    loader = DataLoader(ds, batch_size=4, num_workers=2, **kwargs)
    for _ in range(3):
        assert sum(len(b["lr"]) for b in loader) == 8
    ev = GridPairDataset(m, "val", grid_cfg(), train=False, length=None)
    ev[0]
    assert sum(len(b["lr"]) for b in DataLoader(ev, batch_size=4, num_workers=2, **kwargs)) == len(ev)
