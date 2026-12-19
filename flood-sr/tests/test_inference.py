import numpy as np
import pytest
import torch

from engine_fixtures import SCALE, TINY_EDSR, DX_HR, make_cfg, write_grid
from floodsr.data.scale import ModelSpec
from floodsr.engine.checkpoint import save_checkpoint
from floodsr.engine.inference import infer, predict_array
from floodsr.errors import CompatibilityError
from floodsr.io.gridnc import GridNcReader, GridSpec
from floodsr.io.png import read_png, write_png
from floodsr.models import build_model
from floodsr.models.resunet import ResUNet

CHANNELS = 1


def centre_tap(model):
    # keep only the centre tap of every 3x3 kernel so the model has no spatial context
    for p in model.modules():
        if isinstance(p, torch.nn.Conv2d) and p.kernel_size == (3, 3):
            keep = torch.zeros_like(p.weight)
            keep[:, :, 1, 1] = p.weight[:, :, 1, 1]
            p.weight.data = keep


def tiny_edsr(scale=2, in_channels=CHANNELS):
    torch.manual_seed(0)
    return build_model(TINY_EDSR, in_channels, in_channels, scale).eval()


def test_predict_array_tiled_equals_full():
    model = tiny_edsr()
    centre_tap(model)
    lr = np.random.default_rng(0).uniform(0, 1, (1, 40, 40)).astype(np.float32)
    kw = dict(scale=2, multiple=1, device=torch.device("cpu"), dtype=None)
    tiled = predict_array(model, lr, tile_lr=16, overlap=4, **kw)
    with torch.no_grad():
        full = model(torch.from_numpy(lr)[None])[0].numpy()
    assert tiled.shape == (1, 80, 80)
    assert np.abs(tiled - full).max() < 1e-4


def test_predict_array_context_model_close_to_full():
    model = tiny_edsr()
    lr = np.random.default_rng(1).uniform(0, 1, (1, 40, 40)).astype(np.float32)
    kw = dict(scale=2, multiple=1, device=torch.device("cpu"), dtype=None)
    tiled = predict_array(model, lr, tile_lr=24, overlap=12, **kw)
    with torch.no_grad():
        full = model(torch.from_numpy(lr)[None])[0].numpy()
    # a model with real 3x3 context differs only near tile borders, where the ramp down-weights it
    assert np.abs(tiled - full).max() < 0.15 * np.abs(full).max()


def test_predict_array_odd_size():
    model = ResUNet(2, 2, 3, filters=4, depth=2).eval()
    lr = np.random.default_rng(0).uniform(0, 1, (2, 37, 53)).astype(np.float32)
    out = predict_array(model, lr, scale=3, tile_lr=16, overlap=4, multiple=4, device=torch.device("cpu"), dtype=None)
    assert out.shape == (2, 37 * 3, 53 * 3)
    assert np.isfinite(out).all()


def test_predict_array_nan_input_and_small_image():
    model = tiny_edsr()
    lr = np.full((1, 5, 6), np.nan, dtype=np.float32)
    out = predict_array(model, lr, scale=2, tile_lr=64, overlap=8, multiple=1, device=torch.device("cpu"), dtype=None)
    assert out.shape == (1, 10, 12) and np.isfinite(out).all()


def make_ckpt(tmp_path, scale=SCALE, dx_hr=DX_HR, variables=("depth",), kind="depth", scale_norm=2.0, cfg=None):
    model = tiny_edsr(scale, len(variables))
    spec = ModelSpec("edsr", {k: v for k, v in TINY_EDSR.items() if k not in ("name", "scale", "in_channels", "out_channels")},
                     scale, len(variables), len(variables))
    return save_checkpoint(tmp_path / "run" / "checkpoints" / "best.pt", model=model, model_spec=spec,
                           normalizer={"kind": kind, "scale": scale_norm}, variables=list(variables), cfg=cfg or {}, dx_hr=dx_hr)


def lr_input(tmp_path, nt=3, ny=12, nx=10, dx=DX_HR * SCALE):
    rng = np.random.default_rng(5)
    data = rng.uniform(0, 1.5, (nt, ny, nx)).astype(np.float32)
    data[:, :3, :4] = np.nan
    times = np.array([np.datetime64("2020-01-01") + np.timedelta64(i, "h") for i in range(nt)])
    spec = GridSpec(0.0, ny * dx, dx, nx, ny)
    path = tmp_path / "in" / "lr.nc"
    write_grid(path, spec, times, data)
    return path, spec, data, times


def infer_cfg(tmp_path, ckpt, src, out):
    cfg = make_cfg(tmp_path, "unused", TINY_EDSR)
    cfg.ckpt, cfg.input, cfg.output = str(ckpt), str(src), str(out)
    return cfg


def test_infer_grid_nc(tmp_path):
    ckpt = make_ckpt(tmp_path)
    src, spec, data, times = lr_input(tmp_path)
    out = infer(infer_cfg(tmp_path, ckpt, src, tmp_path / "sr.nc"))
    with GridNcReader(out) as r:
        assert r.spec == spec.refine(SCALE)
        assert np.array_equal(r.times, times)
        assert r.attrs["model"] == "edsr" and int(r.attrs["scale"]) == SCALE and "best.pt" in r.attrs["checkpoint"]
        sr = r.read(1)[0]
    valid = np.kron(~np.isnan(data[1]), np.ones((SCALE, SCALE), dtype=bool))
    assert np.isnan(sr[~valid]).all() and np.isfinite(sr[valid]).all() and (sr[valid] >= 0).all()


def test_infer_hr_mask_from_grid(tmp_path):
    ckpt = make_ckpt(tmp_path)
    src, spec, data, times = lr_input(tmp_path)
    hr_spec = spec.refine(SCALE)
    mask = np.ones((len(times), hr_spec.ny, hr_spec.nx), dtype=np.float32)
    mask[:, :2, :] = np.nan
    write_grid(tmp_path / "mask.nc", hr_spec, times, mask)
    cfg = infer_cfg(tmp_path, ckpt, src, tmp_path / "sr.nc")
    cfg.infer.hr_mask = str(tmp_path / "mask.nc")
    with GridNcReader(infer(cfg)) as r:
        sr = r.read(0)[0]
    assert np.isnan(sr[:2]).all() and np.isfinite(sr[2:]).all()


def test_infer_rejects_wrong_scale(tmp_path):
    ckpt = make_ckpt(tmp_path, scale=4)
    src, *_ = lr_input(tmp_path)
    with pytest.raises(CompatibilityError, match="scale"):
        infer(infer_cfg(tmp_path, ckpt, src, tmp_path / "sr.nc"))
    assert not (tmp_path / "sr.nc").exists()


def test_infer_rejects_wrong_variables(tmp_path):
    ckpt = make_ckpt(tmp_path, variables=("r", "g", "b"), kind="png", scale_norm=255.0, dx_hr=None)
    src, *_ = lr_input(tmp_path)
    with pytest.raises(CompatibilityError):
        infer(infer_cfg(tmp_path, ckpt, src, tmp_path / "sr.nc"))


def test_infer_png_file_and_dir(tmp_path):
    ckpt = make_ckpt(tmp_path, variables=("r", "g", "b"), kind="png", scale_norm=255.0, dx_hr=None)
    rng = np.random.default_rng(0)
    src = tmp_path / "pngs"
    for name in ("a", "b"):
        write_png(src / f"{name}.png", rng.integers(0, 256, (3, 9, 7), dtype=np.uint8))
    out = infer(infer_cfg(tmp_path, ckpt, src, tmp_path / "out"))
    assert sorted(p.name for p in out.glob("*.png")) == ["a.png", "b.png"]
    assert read_png(out / "a.png").shape == (3, 18, 14)
    single = infer(infer_cfg(tmp_path, ckpt, src / "a.png", tmp_path / "one.png"))
    assert read_png(single).shape == (3, 18, 14)
    assert np.array_equal(read_png(single), read_png(out / "a.png"))


def ugrid_times(n=3):
    return np.array([np.datetime64("2020-01-01") + np.timedelta64(i, "h") for i in range(n)], dtype="datetime64[ns]")


def test_infer_dflowfm_single_equals_partitioned(tmp_path):
    from ugrid_fixtures import make_ugrid_map

    ckpt = make_ckpt(tmp_path, dx_hr=1.0)
    times = ugrid_times()
    single = make_ugrid_map(tmp_path / "single", 1, False, times, dx=2.0)
    parts = make_ugrid_map(tmp_path / "parts", 2, True, times, dx=2.0)
    out_single = infer(infer_cfg(tmp_path, ckpt, single, tmp_path / "single_sr.nc"))
    out_parts = infer(infer_cfg(tmp_path, ckpt, tmp_path / "parts" / "sample_*_map.nc", tmp_path / "parts_sr.nc"))
    with GridNcReader(out_single) as a, GridNcReader(out_parts) as b:
        assert a.spec == GridSpec(0.0, 4.0, 1.0, 12, 4)
        assert np.array_equal(a.times, times) and a.attrs["source"] == str(single)
        assert a.read(2).shape == (1, 4, 12) and np.isfinite(a.read(2)).all()
        for t in range(len(times)):
            assert np.allclose(a.read(t), b.read(t), atol=1e-5)


def test_infer_dflowfm_hr_mask_from_mesh(tmp_path):
    from ugrid_fixtures import make_ugrid_map

    ckpt = make_ckpt(tmp_path, dx_hr=1.0)
    times = ugrid_times(2)
    coarse = make_ugrid_map(tmp_path / "coarse", 1, False, times, dx=2.0)
    fine = make_ugrid_map(tmp_path / "fine", 1, False, times, dx=2.0)
    cfg = infer_cfg(tmp_path, ckpt, coarse, tmp_path / "sr.nc")
    cfg.infer.hr_mask = str(fine)
    with GridNcReader(infer(cfg)) as r:
        assert np.isfinite(r.read(0)).all()


def test_infer_dflowfm_needs_grid_checkpoint(tmp_path):
    from ugrid_fixtures import make_ugrid_map

    ckpt = make_ckpt(tmp_path, dx_hr=None)
    src = make_ugrid_map(tmp_path / "m", 1, False, ugrid_times(2), dx=2.0)
    with pytest.raises(CompatibilityError, match="grid checkpoint"):
        infer(infer_cfg(tmp_path, ckpt, src, tmp_path / "sr.nc"))


@pytest.mark.parametrize("dx_hr,kind", [(None, "depth"), (DX_HR, "png")])
def test_infer_grid_rejects_non_grid_checkpoint(tmp_path, dx_hr, kind):
    ckpt = make_ckpt(tmp_path, dx_hr=dx_hr, kind=kind)
    src, *_ = lr_input(tmp_path)
    with pytest.raises(CompatibilityError, match="grid checkpoint"):
        infer(infer_cfg(tmp_path, ckpt, src, tmp_path / "sr.nc"))
    assert not (tmp_path / "sr.nc").exists()


def test_infer_rejects_output_equal_input(tmp_path):
    ckpt = make_ckpt(tmp_path)
    src, _, data, _ = lr_input(tmp_path)
    before = src.read_bytes()
    for spelled in (src, src.parent / ".." / "in" / "lr.nc"):
        with pytest.raises(ValueError, match="also an input"):
            infer(infer_cfg(tmp_path, ckpt, src, spelled))
    assert src.read_bytes() == before


def test_infer_rejects_png_dir_as_output(tmp_path):
    ckpt = make_ckpt(tmp_path, variables=("r", "g", "b"), kind="png", scale_norm=255.0, dx_hr=None)
    src = tmp_path / "pngs"
    write_png(src / "a.png", np.zeros((3, 8, 8), dtype=np.uint8))
    with pytest.raises(ValueError, match="also an input"):
        infer(infer_cfg(tmp_path, ckpt, src, src))
    with pytest.raises(ValueError, match="also an input"):
        infer(infer_cfg(tmp_path, ckpt, src / "a.png", src / "a.png"))


def test_infer_failure_keeps_existing_output_and_leaves_no_partial(tmp_path, monkeypatch):
    from floodsr.engine import inference

    ckpt = make_ckpt(tmp_path)
    src, *_ = lr_input(tmp_path)
    out = tmp_path / "sr.nc"
    infer(infer_cfg(tmp_path, ckpt, src, out))
    good = out.read_bytes()
    real, calls = inference.predict_array, []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("boom")
        return real(*a, **k)

    monkeypatch.setattr(inference, "predict_array", flaky)
    with pytest.raises(RuntimeError, match="boom"):
        infer(infer_cfg(tmp_path, ckpt, src, out))
    assert out.read_bytes() == good and not list(tmp_path.glob("*.partial"))
    out.unlink()
    calls.clear()
    with pytest.raises(RuntimeError, match="boom"):
        infer(infer_cfg(tmp_path, ckpt, src, out))
    assert not out.exists() and not list(tmp_path.glob("*.partial"))
