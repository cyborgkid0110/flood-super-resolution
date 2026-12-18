import os
import subprocess
import sys

import netCDF4
import numpy as np
import pytest
import xarray as xr
from PIL import Image

from floodsr.io.gridnc import GridNcReader, GridNcWriter, GridSpec
from floodsr.io.png import depth_to_rgb, read_png, rgb_to_depth, write_png


@pytest.mark.parametrize("dx", [0.5, 2.5])
@pytest.mark.parametrize("scale", [3, 6])
def test_refine_coarsen_preserves_extent_at_utm_origin(dx, scale):
    coarse = GridSpec(500_000.125, 5_000_000.25, dx, 7, 5, "EPSG:32615")
    fine = coarse.refine(scale)

    assert fine.coarsen(scale) == coarse
    assert (fine.nx, fine.ny) == (7 * scale, 5 * scale)
    assert fine.bounds == coarse.bounds
    np.testing.assert_allclose(
        fine.y_centers().reshape(coarse.ny, scale).mean(axis=1),
        coarse.y_centers(),
        rtol=0,
        atol=1e-9,
    )
    with pytest.raises(ValueError):
        coarse.coarsen(scale)


def test_decimal_spacing_roundtrips_at_scale_three():
    coarse = GridSpec(500_000.125, 5_000_000.25, 0.21, 7, 5)
    fine = coarse.refine(3)
    recovered = fine.coarsen(3)

    assert fine.dx == coarse.dx / 3
    assert recovered == coarse
    assert hash(recovered) == hash(coarse)


def test_single_column_utm_grid_preserves_spec_on_roundtrip(tmp_path):
    path = tmp_path / "single-column.nc"
    spec = GridSpec(500_000.125, 5_000_000.25, 0.1, 1, 5)
    times = np.array(["2025-07-31"], dtype="datetime64[D]")
    depth = np.arange(5, dtype=np.float32).reshape(5, 1)
    with GridNcWriter(path, spec, ["depth"], times) as writer:
        writer.write(0, {"depth": depth})

    with GridNcReader(path) as reader:
        np.testing.assert_array_equal(reader.read(0)[0], depth)
        assert reader.spec == spec


def test_streamed_grid_preserves_time_coordinates_fill_and_edge_tiles(tmp_path):
    spec = GridSpec(500_000.125, 5_000_000.25, 0.5 / 6, 11, 7, "EPSG:32615")
    times = np.datetime64("2025-07-31T01:00:00.123456789") + np.arange(300)
    path = tmp_path / "canonical.nc"
    base = np.arange(spec.ny * spec.nx, dtype=np.float32).reshape(spec.ny, spec.nx)
    base[-1, -1] = np.nan

    with GridNcWriter(path, spec, ["depth", "velocity"], times, chunk=256) as writer:
        for i in range(1, len(times)):
            writer.write(i, {"depth": base + i, "velocity": base - i})

    with netCDF4.Dataset(path) as nc:
        assert nc.variables["depth"].chunking() == [1, 7, 11]
        assert np.isnan(nc.variables["depth"]._FillValue)
        x = nc.variables["x"][:]
        y = nc.variables["y"][:]
        assert np.all(np.diff(x) > 0)
        assert np.all(np.diff(y) < 0)
        np.testing.assert_allclose(np.diff(x), spec.dx, rtol=0, atol=1e-9)
        np.testing.assert_allclose(np.diff(y), -spec.dx, rtol=0, atol=1e-9)
        assert x[0] == spec.x0 + spec.dx / 2
        assert y[0] == spec.y_top - spec.dx / 2

    with GridNcReader(path) as reader:
        assert reader.spec == spec
        np.testing.assert_array_equal(reader.times, times)
        assert np.isnan(reader.read(0)).all()
        for i in [299, 1, 127]:
            tile = reader.read(i, slice(5, 50), slice(8, 50), ["velocity", "depth"])
            assert tile.dtype == np.float32
            np.testing.assert_array_equal(tile[0], base[5:, 8:] - i)
            np.testing.assert_array_equal(tile[1], base[5:, 8:] + i)


class _TileDataset:
    def __init__(self, reader):
        self.reader = reader

    def __len__(self):
        return len(self.reader.times)

    def __getitem__(self, i):
        return os.getpid(), self.reader.read(i, slice(-2, None), slice(-3, None))


@pytest.mark.skipif(sys.platform == "win32", reason="requires fork")
def test_two_fork_workers_read_after_parent_open(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "fork.nc"
    spec = GridSpec(0, 4, 1, 5, 4)
    times = np.datetime64("2025-07-31") + np.arange(6)
    depth = np.arange(20, dtype=np.float32).reshape(4, 5)

    with GridNcWriter(path, spec, ["depth"], times) as writer:
        for i in range(len(times)):
            writer.write(i, {"depth": depth + i})

    with GridNcReader(path) as reader:
        np.testing.assert_array_equal(reader.read(0)[0], depth)
        loader = torch.utils.data.DataLoader(
            _TileDataset(reader), num_workers=2, batch_size=None, multiprocessing_context="fork"
        )
        worker_pids = set()
        for i, (pid, tile) in enumerate(loader):
            worker_pids.add(pid)
            np.testing.assert_array_equal(tile.numpy()[0], depth[-2:, -3:] + i)
        assert len(worker_pids) == 2
        assert os.getpid() not in worker_pids
        np.testing.assert_array_equal(reader.read(5)[0], depth + 5)


def test_external_south_up_grid_is_rejected(tmp_path):
    path = tmp_path / "south-up.nc"
    with xr.Dataset(
        {"depth": (("time", "y", "x"), [[[1.0, 1.0], [2.0, 2.0]]])},
        coords={"time": [np.datetime64("2025-07-31")], "y": [0.5, 1.5], "x": [0.5, 1.5]},
        attrs={"dx": 1.0, "dy": 1.0},
    ) as data:
        data.to_netcdf(path)

    with pytest.raises(ValueError):
        GridNcReader(path)


def test_cropped_grid_cannot_silently_inherit_original_origin(tmp_path):
    original = tmp_path / "original.nc"
    cropped = tmp_path / "crop.nc"
    spec = GridSpec(500_000, 5_000_000, 0.5, 4, 3)
    times = np.array(["2025-07-31T01:00"], dtype="datetime64[m]")
    depth = np.arange(12, dtype=np.float32).reshape(3, 4)
    with GridNcWriter(original, spec, ["depth"], times) as writer:
        writer.write(0, {"depth": depth})
    with xr.open_dataset(original) as data:
        data.isel(y=slice(1, None), x=slice(2, None)).to_netcdf(cropped)

    with GridNcReader(cropped) as reader:
        assert reader.spec == GridSpec(500_001, 4_999_999.5, 0.5, 2, 2)
        np.testing.assert_array_equal(reader.read(0)[0], depth[1:, 2:])


@pytest.mark.parametrize("date", ["2025-07-31", "1970-01-01"])
def test_external_grid_nanosecond_time_respects_reference_date(tmp_path, date):
    path = tmp_path / "subsecond.nc"
    start = np.datetime64(f"{date}T01:00:00.123456789")
    times = start + np.arange(2)
    with xr.Dataset(
        {"depth": (("time", "y", "x"), [[[1.0, 1.0]], [[2.0, 2.0]]])},
        coords={"time": times, "y": [1.5], "x": [0.5, 1.5]},
        attrs={"dx": 1.0, "dy": 1.0},
    ) as data:
        data.to_netcdf(path)

    with GridNcReader(path) as reader:
        np.testing.assert_array_equal(reader.times, times)


@pytest.mark.parametrize("mode", ["RGBA", "P", "L"])
def test_png_modes_decode_to_rgb_without_alpha_compositing(tmp_path, mode):
    path = tmp_path / f"{mode}.png"
    if mode == "RGBA":
        image = Image.new(mode, (2, 1))
        image.putdata([(12, 32, 64, 0), (255, 127, 3, 127)])
        expected = [[[12, 255]], [[32, 127]], [[64, 3]]]
    elif mode == "P":
        image = Image.new(mode, (2, 1))
        image.putpalette([12, 32, 64, 255, 127, 3] + [0] * 762)
        image.putdata([0, 1])
        image.info["transparency"] = 0
        expected = [[[12, 255]], [[32, 127]], [[64, 3]]]
    else:
        image = Image.new(mode, (2, 1))
        image.putdata([3, 127])
        expected = [[[3, 127]]] * 3
    image.save(path)

    rgb = read_png(path)
    assert rgb.dtype == np.uint8
    np.testing.assert_array_equal(rgb, expected)


def test_turbo_depth_roundtrip_through_png(tmp_path):
    vmin, vmax = 0.25, 3.75
    depth = np.linspace(vmin, vmax, 17 * 31, dtype=np.float32).reshape(1, 17, 31)
    path = tmp_path / "depth.png"

    write_png(path, depth_to_rgb(depth, "turbo", vmin, vmax))
    recovered = rgb_to_depth(read_png(path), "turbo", vmin, vmax)

    assert recovered.dtype == np.float32
    np.testing.assert_allclose(recovered, depth, rtol=0, atol=(vmax - vmin) / 510 + 1e-6)


def test_io_imports_without_loading_torch():
    code = "import sys; from floodsr.io import gridnc, png; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
