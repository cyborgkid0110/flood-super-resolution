import numpy as np
import pytest

from floodsr.io.dflowfm import open_map
from floodsr.io.gridnc import GridSpec
from floodsr.io.rasterize import aligned_grids, face_index_map, rasterize
from ugrid_fixtures import make_ugrid_map


def test_aligned_grids():
    bounds = (1.3, 2.7, 41.1, 30.2)
    hr, lr = aligned_grids(bounds, dx_hr=1, scale=4, crs="EPSG:32615")
    assert lr == GridSpec(0, 32, 4, 11, 8, "EPSG:32615")
    assert lr.refine(4) == hr


def test_aligned_grids_negative_bounds_and_fractional_spacing():
    hr, lr = aligned_grids((-1.6, -0.37, -0.16, 0.09), 0.125, 3, None)
    assert lr.bounds == (-1.875, -0.375, 0.0, 0.375)
    assert lr.refine(3) == hr


def test_aligned_grids_rejects_bool_scale():
    with pytest.raises(ValueError, match="scale must be an integer"):
        aligned_grids((0, 0, 24, 8), 1, True, None)


def test_rasterize_regular_mesh_exact(tmp_path):
    path = make_ugrid_map(tmp_path, 1, False, ["2026-01-01"], 4)
    spec = GridSpec(-4, 12, 4, 8, 4)
    with open_map(path) as uds:
        index_map = face_index_map(uds.grid, spec)
        values = uds.mesh2d_waterdepth.values[0]
    expected = np.full((4, 8), -1, dtype=np.int64)
    expected[1:3, 1:7] = np.arange(12).reshape(2, 6)[::-1]
    np.testing.assert_array_equal(index_map, expected)
    assert index_map.dtype == np.int64
    depth = rasterize(values, index_map)
    assert depth.dtype == np.float32
    np.testing.assert_array_equal(depth[1:3, 1:7], values.reshape(2, 6)[::-1])
    assert np.isnan(depth[expected == -1]).all()


def test_rasterize_block_consistency(tmp_path):
    path = make_ugrid_map(tmp_path, 1, False, ["2026-01-01"], 4)
    hr, lr = aligned_grids((0, 0, 24, 8), 1, 4, None)
    with open_map(path) as uds:
        values = uds.mesh2d_waterdepth.values[0]
        fine = rasterize(values, face_index_map(uds.grid, hr))
        coarse = rasterize(values, face_index_map(uds.grid, lr))
    np.testing.assert_array_equal(fine.reshape(lr.ny, 4, lr.nx, 4).mean(axis=(1, 3)), coarse)
