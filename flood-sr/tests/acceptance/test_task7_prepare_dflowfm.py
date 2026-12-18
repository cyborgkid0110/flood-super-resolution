from pathlib import Path
import subprocess
import sys

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch
import xugrid as xu
import yaml

from floodsr.config import load_config
from floodsr.data.datasets import build_dataset
from floodsr.data.manifest import Manifest
from floodsr.data.prepare import prepare
from floodsr.errors import DataPrepError
from floodsr.io.gridnc import GridNcReader

_ACCEPTANCE_DIR = str(Path(__file__).resolve().parent)
if _ACCEPTANCE_DIR not in sys.path:
    sys.path.append(_ACCEPTANCE_DIR)
from helpers import block_mean_downsample, synthetic_depth_field

DAY = np.datetime64("2026-01-01")


def _write_ugrid_series(
    out_dir: Path,
    series_2d: np.ndarray,
    dx: float,
    times: np.ndarray,
    *,
    x0: float = 0.0,
    y0: float = 0.0,
    partitions: int = 1,
    ghost: bool = False,
    drop_nan_faces: bool = False,
) -> Path | list[Path]:
    # series_2d has shape (nt, ny, nx) north-up; row 0 is north edge y0 + ny*dx.
    out_dir.mkdir(parents=True, exist_ok=True)
    nt, ny, nx = series_2d.shape
    x, y = np.meshgrid(
        x0 + np.arange(nx + 1, dtype=np.float64) * dx,
        y0 + np.arange(ny + 1, dtype=np.float64) * dx,
    )
    ll = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)[:-1, :-1].ravel()
    nodes = ll[:, None] + [0, 1, nx + 2, nx + 1]
    full_grid = xu.Ugrid2d(x.ravel(), y.ravel(), -1, nodes, name="mesh2d")

    flat = series_2d[:, ::-1, :].reshape(nt, ny * nx).astype(np.float32)
    cols_all = np.tile(np.arange(nx), ny)
    keep = np.isfinite(flat[0]) if drop_nan_faces else np.ones(full_grid.n_face, dtype=bool)
    keep_idx = np.flatnonzero(keep)
    grid = full_grid.topology_subset(keep_idx)
    flat = flat[:, keep_idx]
    cols = cols_all[keep_idx]

    col_groups = np.array_split(np.arange(nx), partitions)
    owners = np.empty(nx, dtype=np.int32)
    for pid, grp in enumerate(col_groups):
        owners[grp] = pid

    files = []
    for pid, grp in enumerate(col_groups):
        margin = 1 if ghost else 0
        sel = np.flatnonzero((cols >= grp[0] - margin) & (cols <= grp[-1] + margin))
        part = grid.topology_subset(sel)
        ds = part.to_dataset()
        dim = part.face_dimension
        ds = ds.assign_coords(
            time=np.asarray(times, dtype="datetime64[ns]"),
            mesh2d_face_x=(dim, part.face_x, {"standard_name": "projection_x_coordinate"}),
            mesh2d_face_y=(dim, part.face_y, {"standard_name": "projection_y_coordinate"}),
        )
        ds["mesh2d"].attrs["face_coordinates"] = "mesh2d_face_x mesh2d_face_y"
        dom = owners[cols[sel]]
        vals = np.where((dom == pid)[None, :], flat[:, sel], np.float32(999.0))
        ds["mesh2d_flowelem_domain"] = (dim, dom.astype("int32"))
        ds["mesh2d_flowelem_globalnr"] = (dim, (sel + 1).astype("int32"))
        ds["mesh2d_waterdepth"] = (("time", dim), vals)
        ds["mesh2d_waterdepth"].attrs.update(mesh="mesh2d", location="face")
        fname = "event_map.nc" if partitions == 1 else f"event_{pid:04d}_map.nc"
        path = out_dir / fname
        ds.to_netcdf(path)
        files.append(path)
    return files[0] if partitions == 1 else files


def _make_base_cfg(tmp_path: Path, events: list[dict], *, dx_hr: float = 1.0, scale: int = 4):
    cfg = load_config(["data=dflowfm_example"])
    cfg.paths.prepared_dir = str(tmp_path / "prepared")
    cfg.data.name = "qa_dfm"
    cfg.data.dx_hr = dx_hr
    cfg.data.scale = scale
    cfg.data.dx_lr = None
    cfg.data.events = events
    cfg.data.patch_lr = 4
    return cfg


def test_prepare_hr_single_lr_partitioned_alignment_dataset_and_auto_scale(tmp_path):
    t_hr = DAY + np.arange(6) * np.timedelta64(600, "s")
    t_lr = DAY + np.array([0, 1200, 2400, 3600], dtype="timedelta64[s]") + np.timedelta64(500, "ms")
    # Common timestamps with tolerance_s=1 are HR indices [0, 2, 4] matching LR indices [0, 1, 2].
    base_lr = synthetic_depth_field(8, 12, max_depth=1.5, seed=3)
    # Shift LR mesh east/north slightly wider than HR so mesh-bounds intersection is exercised.
    lr_series = np.stack([base_lr * np.float32(1.0 + 0.1 * i) for i in range(len(t_lr))], axis=0)
    # Build HR from the same block-constant values so HR 4x4 block means equal LR exactly.
    hr_base = np.repeat(np.repeat(base_lr, 4, axis=0), 4, axis=1)
    hr_series = np.stack(
        [hr_base * np.float32(1.0 + 0.05 * i) for i in range(len(t_hr))], axis=0
    )
    # Val event has 10x larger depths to verify auto depth_scale uses train split only.
    val_hr_series = hr_series * np.float32(10.0)
    val_lr_series = lr_series * np.float32(10.0)

    ev_a_hr = _write_ugrid_series(tmp_path / "a_hr", hr_series, 1.0, t_hr, partitions=1, drop_nan_faces=True)
    _write_ugrid_series(tmp_path / "a_lr", lr_series, 4.0, t_lr, partitions=3, ghost=True, drop_nan_faces=True)
    ev_b_hr = _write_ugrid_series(tmp_path / "b_hr", val_hr_series, 1.0, t_hr, partitions=1, drop_nan_faces=True)
    _write_ugrid_series(tmp_path / "b_lr", val_lr_series, 4.0, t_lr, partitions=2, ghost=True, drop_nan_faces=True)

    cfg = _make_base_cfg(
        tmp_path,
        [
            {"name": "ev_a", "hr": str(ev_a_hr), "lr": str(tmp_path / "a_lr"), "split": "train"},
            {"name": "ev_b", "hr": str(ev_b_hr), "lr": str(tmp_path / "b_lr"), "split": "val"},
        ],
    )
    manifest_path = prepare(cfg)
    raw = yaml.safe_load(manifest_path.read_text())
    assert type(raw["normalizer"]["scale"]) is float

    manifest = Manifest.load(manifest_path)
    assert manifest.source == "grid"
    assert manifest.scale == 4
    assert manifest.channels == 1
    assert manifest.variables == ["depth"]

    tr_entry = manifest.splits["train"][0]
    with GridNcReader(tr_entry["hr"]) as hr, GridNcReader(tr_entry["lr"]) as lr:
        assert lr.spec.refine(4) == hr.spec
        np.testing.assert_array_equal(hr.times, t_hr[[0, 2, 4]])
        np.testing.assert_array_equal(lr.times, hr.times)
        train_finite = np.concatenate([hr.read(t)[0][np.isfinite(hr.read(t)[0])] for t in range(3)])
        expected_scale = float(np.percentile(train_finite, 99.9))
        assert manifest.normalizer["scale"] == pytest.approx(expected_scale, rel=1e-6)
        # Ensure ghost value 999 never leaked into LR.
        assert np.nanmax(lr.read(0)) < 10.0

    # End-to-end: prepared output loads cleanly in build_dataset and yields aligned items.
    cfg.data.sampling.min_valid_frac = 0.2
    ds_eval = build_dataset(manifest, "train", cfg.data, train=False)
    assert len(ds_eval) > 0
    norm = ds_eval.normalizer
    checked_blocks = 0
    for idx in range(len(ds_eval)):
        item = ds_eval[idx]
        lr_t, hr_t, mask_t = item["lr"], item["hr"], item["mask"]
        assert torch.isfinite(lr_t).all() and torch.isfinite(hr_t).all()
        assert hr_t.shape == (1, lr_t.shape[1] * 4, lr_t.shape[2] * 4)
        hr_m = np.where(mask_t[0].numpy() > 0.5, norm.denormalize(hr_t[0].numpy()), np.nan)
        lr_m = norm.denormalize(lr_t[0].numpy())
        bm = block_mean_downsample(hr_m, 4, min_valid_frac=1.0)
        ok = np.isfinite(bm)
        if ok.any():
            np.testing.assert_allclose(bm[ok], lr_m[ok], rtol=1e-5, atol=1e-5)
            checked_blocks += int(ok.sum())
    assert checked_blocks > 0


def test_prepare_bbox_intersection_stride_range_drop_dry_clamp_warnings_and_idempotent(tmp_path, caplog):
    times = DAY + np.arange(8) * np.timedelta64(600, "s")
    # HR covers [0, 24]x[0, 16]; LR covers [4, 28]x[0, 16] -> intersection [4, 24]x[0, 16].
    hr_s = np.ones((8, 16, 24), dtype=np.float32) * 0.5
    hr_s[0] = 0.0
    hr_s[1] = -0.25  # Negative leading dry step: clamped to 0, still dropped by drop_initial_dry.
    hr_s[3, 0, 5] = -0.1  # Negative cell on kept wet step (index 3): clamped to 0 with warning.
    hr_s[:, 0:2, 0:2] = np.nan  # Outside-domain NaN must stay NaN (not clamped to 0).
    lr_s = np.ones((8, 4, 6), dtype=np.float32) * 0.5

    hr_path = _write_ugrid_series(tmp_path / "hr", hr_s, 1.0, times, x0=0.0, drop_nan_faces=True)
    _write_ugrid_series(tmp_path / "lr", lr_s, 4.0, times, x0=4.0, partitions=2, ghost=True)

    # Set dx_hr=2.5 (scale=2 -> dx_lr=5.0) so HR median face size 1.0 differs by >50%.
    cfg = _make_base_cfg(
        tmp_path,
        [{"name": "ev1", "hr": str(hr_path), "lr": str(tmp_path / "lr"), "split": "train"}],
        dx_hr=2.5,
        scale=2,
    )
    cfg.data.time.stride = 2
    cfg.data.time.range = [str(times[1]), str(times[6])]
    cfg.data.time.drop_initial_dry = True

    with caplog.at_level("WARNING"):
        m_path = prepare(cfg)
    assert "median face size" in caplog.text
    assert "negative" in caplog.text

    m1 = Manifest.load(m_path)
    entry = m1.splits["train"][0]
    with GridNcReader(entry["hr"]) as hr, GridNcReader(entry["lr"]) as lr:
        # Selected indices from [1..6] with stride 2 are [1, 3, 5]; index 1 is dry -> kept [3, 5].
        np.testing.assert_array_equal(hr.times, times[[3, 5]])
        np.testing.assert_array_equal(lr.times, hr.times)
        # Intersection x in [4, 24], snapped outward to dx_lr=5 -> [0, 25].
        assert lr.spec.bounds[0] <= 4.0 and lr.spec.bounds[2] >= 24.0
        d0 = hr.read(0)[0]
        assert np.nanmin(d0) >= 0.0
        assert np.isnan(d0).any()

    # Idempotent rerun produces identical manifest and array contents.
    text1 = m_path.read_text()
    with GridNcReader(entry["hr"]) as hr:
        snap = [hr.read(t) for t in entry["t_indices"]]
    prepare(cfg)
    assert m_path.read_text() == text1
    with GridNcReader(entry["hr"]) as hr:
        for t, arr in enumerate(snap):
            np.testing.assert_array_equal(hr.read(t), arr)

    # Explicit bbox overrides intersection.
    cfg.data.dx_hr = 1.0
    cfg.data.scale = 4
    cfg.data.bbox = [4.0, 0.0, 20.0, 16.0]
    m2 = Manifest.load(prepare(cfg))
    with GridNcReader(m2.splits["train"][0]["hr"]) as hr:
        assert hr.spec.bounds == (4.0, 0.0, 20.0, 16.0)


@pytest.mark.parametrize("mode", ["by_time", "random"])
def test_prepare_three_way_splits_and_conflicts(tmp_path, mode):
    times = DAY + np.arange(10) * np.timedelta64(600, "s")
    hr_s = np.ones((10, 8, 8), dtype=np.float32) * 0.4
    lr_s = np.ones((10, 2, 2), dtype=np.float32) * 0.4
    hr_p = _write_ugrid_series(tmp_path / "hr", hr_s, 1.0, times)
    lr_p = _write_ugrid_series(tmp_path / "lr", lr_s, 4.0, times)

    cfg = _make_base_cfg(tmp_path, [{"name": "e1", "hr": str(hr_p), "lr": str(lr_p), "split": "train"}])
    cfg.data.split = OmegaConf.create(
        {"mode": mode, "ratios": {"train": 0.6, "val": 0.2, "test": 0.2}, "seed": 7}
    )
    splits = Manifest.load(prepare(cfg)).splits
    counts = {k: sum(len(e["t_indices"]) for e in v) for k, v in splits.items()}
    assert counts == {"train": 6, "val": 2, "test": 2}
    seen = [t for v in splits.values() for e in v for t in e["t_indices"]]
    assert sorted(seen) == list(range(10))

    # dx_hr/scale/dx_lr conflict and missing scale/dx_lr raise DataPrepError.
    cfg_bad = _make_base_cfg(tmp_path, [{"name": "e1", "hr": str(hr_p), "lr": str(lr_p), "split": "train"}])
    cfg_bad.data.dx_lr = 8.0
    with pytest.raises(DataPrepError):
        prepare(cfg_bad)
    cfg_bad.data.scale = None
    cfg_bad.data.dx_lr = None
    with pytest.raises(DataPrepError):
        prepare(cfg_bad)


def test_prepare_memory_flat_across_60_timesteps(tmp_path):
    # Compare peak RSS of 10-step vs 60-step partitioned runs in isolated subprocesses.
    script = """
import resource, sys
from pathlib import Path
import numpy as np
from floodsr.config import load_config
from floodsr.data.prepare import prepare
sys.path.append(sys.argv[1])
from test_task7_prepare_dflowfm import _write_ugrid_series, DAY

tmp = Path(sys.argv[2])
nt = int(sys.argv[3])
times = DAY + np.arange(nt) * np.timedelta64(60, "s")
hr_s = np.full((nt, 64, 64), 0.5, dtype=np.float32)
lr_s = np.full((nt, 16, 16), 0.5, dtype=np.float32)
hr_p = _write_ugrid_series(tmp / "hr", hr_s, 1.0, times, partitions=1)
_write_ugrid_series(tmp / "lr", lr_s, 4.0, times, partitions=2, ghost=True)
del hr_s, lr_s
cfg = load_config(["data=dflowfm_example"])
cfg.paths.prepared_dir = str(tmp / "prep")
cfg.data.name = "mem"
cfg.data.events = [{"name": "e", "hr": str(hr_p), "lr": str(tmp / "lr"), "split": "train"}]
prepare(cfg)
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
"""
    rss = {}
    for nt in (10, 60):
        out = subprocess.check_output(
            [sys.executable, "-c", script, _ACCEPTANCE_DIR, str(tmp_path / f"run_{nt}"), str(nt)],
            text=True,
        ).strip()
        rss[nt] = float(out.splitlines()[-1])
    # 60 timesteps must not blow up RSS compared to 10 timesteps (allow small overhead < 60 MB).
    assert rss[60] - rss[10] < 60.0, f"RSS grew with timesteps: 10-step={rss[10]:.1f}MB, 60-step={rss[60]:.1f}MB"
