import subprocess
import sys

import netCDF4
import numpy as np
import pytest

from floodsr.io.gridnc import GridNcReader, GridNcWriter, GridSpec


def test_gridspec_refine_coarsen_roundtrip():
    spec = GridSpec(x0=0.0, y_top=100.0, dx=4.0, nx=10, ny=8, crs="EPSG:32610")
    assert spec.bounds == (0.0, 68.0, 40.0, 100.0)

    fine = spec.refine(4)
    assert fine.dx == 1.0
    assert fine.nx == 40
    assert fine.ny == 32
    assert fine.x0 == spec.x0
    assert fine.y_top == spec.y_top
    assert fine.crs == spec.crs
    assert fine.coarsen(4) == spec

    with pytest.raises(ValueError):
        fine.coarsen(3)


def test_centers_north_up():
    spec = GridSpec(x0=10.0, y_top=50.0, dx=2.0, nx=5, ny=4)
    xc = spec.x_centers()
    yc = spec.y_centers()
    assert len(xc) == 5
    assert len(yc) == 4
    assert xc[0] == pytest.approx(11.0)
    assert np.all(np.diff(xc) > 0)
    assert yc[0] == pytest.approx(49.0)
    assert np.all(np.diff(yc) < 0)


def test_writer_reader_roundtrip(tmp_path):
    rng = np.random.default_rng(42)
    spec = GridSpec(x0=100.0, y_top=200.0, dx=2.5, nx=12, ny=10, crs="EPSG:32615")
    times = np.array(
        ["2024-01-01T00:00:00", "2024-01-01T01:00:00", "2024-01-01T02:00:00"],
        dtype="datetime64[s]",
    )
    data = rng.random((3, spec.ny, spec.nx), dtype=np.float32)
    data[0, 1, 2] = np.nan
    data[1, 3:5, 4:6] = np.nan
    data[2, :, 0] = np.nan

    path = tmp_path / "sub" / "grid.nc"
    attrs = {"source": "synthetic", "rasterize_method": "face_center"}
    with GridNcWriter(path, spec, ["depth"], times, attrs=attrs, chunk=8) as w:
        for t in range(len(times)):
            w.write(t, {"depth": data[t]})

    with netCDF4.Dataset(path, "r") as ds:
        var = ds.variables["depth"]
        assert var.dtype == np.float32
        assert var.chunking() == [1, 8, 8]
        filters = var.filters()
        assert filters["zlib"] is True
        assert filters["complevel"] == 4
        assert np.isnan(var._FillValue)
        assert float(ds.getncattr("dx")) == pytest.approx(spec.dx)
        assert ds.getncattr("crs") == spec.crs

    reader = GridNcReader(path)
    assert reader.spec == spec
    assert reader.variables == ["depth"]
    assert np.array_equal(reader.times, times)
    assert reader.attrs["source"] == "synthetic"
    assert reader.attrs["crs"] == spec.crs

    for t in range(len(times)):
        got = reader.read(t)
        assert got.shape == (1, spec.ny, spec.nx)
        assert got.dtype == np.float32
        assert np.array_equal(np.isnan(got[0]), np.isnan(data[t]))
        valid = ~np.isnan(data[t])
        np.testing.assert_allclose(got[0][valid], data[t][valid], rtol=0, atol=0)

    sub = reader.read(1, slice(2, 5), slice(3, 7))
    assert sub.shape == (1, 3, 4)
    expected = data[1, 2:5, 3:7]
    assert np.array_equal(np.isnan(sub[0]), np.isnan(expected))
    valid = ~np.isnan(expected)
    np.testing.assert_allclose(sub[0][valid], expected[valid], rtol=0, atol=0)
    reader.close()


def test_multi_variable_read(tmp_path):
    spec = GridSpec(x0=0.0, y_top=10.0, dx=1.0, nx=4, ny=3)
    times = np.array(["2024-01-01T00:00:00"], dtype="datetime64[s]")
    depth = np.ones((3, 4), dtype=np.float32)
    vel = np.full((3, 4), 2.5, dtype=np.float32)
    path = tmp_path / "multi.nc"
    with GridNcWriter(path, spec, ["depth", "vel"], times, attrs={}) as w:
        w.write(0, {"depth": depth, "vel": vel})

    reader = GridNcReader(path)
    assert reader.variables == ["depth", "vel"]
    both = reader.read(0)
    assert both.shape == (2, 3, 4)
    np.testing.assert_array_equal(both[0], depth)
    np.testing.assert_array_equal(both[1], vel)
    only_vel = reader.read(0, variables=["vel"])
    assert only_vel.shape == (1, 3, 4)
    np.testing.assert_array_equal(only_vel[0], vel)
    reader.close()


class _TinyNcDataset:
    def __init__(self, reader: GridNcReader):
        self.reader = reader

    def __len__(self) -> int:
        return len(self.reader.times)

    def __getitem__(self, idx: int) -> np.ndarray:
        return self.reader.read(idx)


def test_reader_after_fork(tmp_path):
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    spec = GridSpec(x0=0.0, y_top=16.0, dx=2.0, nx=8, ny=8)
    times = np.arange("2024-01-01T00:00", "2024-01-01T08:00", dtype="datetime64[h]")
    expected = np.stack([np.full((8, 8), float(i), dtype=np.float32) for i in range(len(times))])
    path = tmp_path / "fork.nc"
    with GridNcWriter(path, spec, ["depth"], times, attrs={}) as w:
        for i in range(len(times)):
            w.write(i, {"depth": expected[i]})

    reader = GridNcReader(path)
    # Trigger a read in the parent process before forking workers
    _ = reader.read(0)
    loader = DataLoader(_TinyNcDataset(reader), batch_size=2, num_workers=2, shuffle=False)
    batches = [b.numpy() for b in loader]
    got = np.concatenate(batches, axis=0)
    assert got.shape == (len(times), 1, 8, 8)
    np.testing.assert_array_equal(got[:, 0], expected)
    reader.close()


def test_io_does_not_import_torch():
    code = "import sys, floodsr.io.gridnc, floodsr.io.png; assert 'torch' not in sys.modules"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(("dx", "scale"), [(0.21, 3), (0.5, 3), (0.5, 6), (2.5, 3), (2.5, 6)])
def test_gridspec_decimal_spacing_exact(dx, scale):
    coarse = GridSpec(500_000.125, 5_000_000.25, dx, 7, 5, "EPSG:32615")
    fine = coarse.refine(scale)
    assert fine.coarsen(scale) == coarse
    assert hash(fine.coarsen(scale)) == hash(coarse)


def test_reader_derives_spec_from_coords_and_validates(tmp_path):
    cropped = tmp_path / "cropped.nc"
    with netCDF4.Dataset(cropped, "w") as ds:
        ds.createDimension("time", 1)
        ds.createDimension("y", 2)
        ds.createDimension("x", 2)
        t = ds.createVariable("time", "i8", ("time",))
        t.units = "seconds since 2025-07-31T01:00:00"
        t[:] = [0]
        ds.createVariable("x", "f8", ("x",))[:] = [500_001.25, 500_001.75]
        ds.createVariable("y", "f8", ("y",))[:] = [4_999_999.25, 4_999_998.75]
        ds.createVariable("depth", "f4", ("time", "y", "x"))[:] = np.zeros((1, 2, 2), dtype=np.float32)
        ds.setncattr("x0", 500_000.0)
        ds.setncattr("y_top", 5_000_000.0)
        ds.setncattr("dx", 0.5)
    with GridNcReader(cropped) as reader:
        assert reader.spec == GridSpec(500_001.0, 4_999_999.5, 0.5, 2, 2)

    south_up = tmp_path / "south_up.nc"
    with netCDF4.Dataset(south_up, "w") as ds:
        ds.createDimension("time", 1)
        ds.createDimension("y", 2)
        ds.createDimension("x", 2)
        t = ds.createVariable("time", "i8", ("time",))
        t.units = "seconds since 2025-07-31T00:00:00"
        t[:] = [0]
        ds.createVariable("x", "f8", ("x",))[:] = [0.5, 1.5]
        ds.createVariable("y", "f8", ("y",))[:] = [0.5, 1.5]
        ds.createVariable("depth", "f4", ("time", "y", "x"))[:] = np.zeros((1, 2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="north-up"):
        GridNcReader(south_up)

    aniso = tmp_path / "aniso.nc"
    with netCDF4.Dataset(aniso, "w") as ds:
        ds.createDimension("time", 1)
        ds.createDimension("y", 2)
        ds.createDimension("x", 2)
        t = ds.createVariable("time", "i8", ("time",))
        t.units = "seconds since 2025-07-31T00:00:00"
        t[:] = [0]
        ds.createVariable("x", "f8", ("x",))[:] = [0.5, 1.5]
        ds.createVariable("y", "f8", ("y",))[:] = [3.0, 1.0]
        ds.createVariable("depth", "f4", ("time", "y", "x"))[:] = np.zeros((1, 2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="equal"):
        GridNcReader(aniso)


@pytest.mark.parametrize(
    ("units", "values", "expected"),
    [
        (
            "seconds since 2020-05-01T12:00:00",
            [0, 3600],
            np.array(["2020-05-01T12:00:00", "2020-05-01T13:00:00"], dtype="datetime64[ns]"),
        ),
        (
            "nanoseconds since 2025-07-31 01:00:00.123456789",
            [0, 1],
            np.array(["2025-07-31T01:00:00.123456789", "2025-07-31T01:00:00.123456790"], dtype="datetime64[ns]"),
        ),
    ],
)
def test_reader_decodes_cf_time_units(tmp_path, units, values, expected):
    path = tmp_path / "cf_time.nc"
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", len(values))
        ds.createDimension("y", 2)
        ds.createDimension("x", 2)
        t = ds.createVariable("time", "i8", ("time",))
        t.units = units
        t.calendar = "proleptic_gregorian"
        t[:] = values
        ds.createVariable("x", "f8", ("x",))[:] = [0.5, 1.5]
        ds.createVariable("y", "f8", ("y",))[:] = [1.5, 0.5]
        ds.createVariable("depth", "f4", ("time", "y", "x"))[:] = np.zeros((len(values), 2, 2), dtype=np.float32)
    with GridNcReader(path) as reader:
        np.testing.assert_array_equal(reader.times, expected)


def test_reader_preserves_dx_on_large_utm_coords(tmp_path):
    spec = GridSpec(x0=500_000.0, y_top=5_000_000.0, dx=0.1, nx=1, ny=4, crs="EPSG:32615")
    times = np.array(["2025-07-31T00:00:00"], dtype="datetime64[s]")
    path = tmp_path / "utm_col.nc"
    with GridNcWriter(path, spec, ["depth"], times, attrs={}) as w:
        w.write(0, {"depth": np.zeros((4, 1), dtype=np.float32)})
    with GridNcReader(path) as reader:
        assert reader.spec == spec
        assert reader.spec.dx == 0.1
