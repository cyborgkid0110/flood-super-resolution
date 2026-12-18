import numpy as np
import pytest

from floodsr.errors import DataPrepError
from floodsr.io.dflowfm import (
    common_times,
    find_map_files,
    median_face_size,
    mesh_bounds,
    open_map,
    select_time_indices,
)
from floodsr.io.gridnc import GridSpec
from floodsr.io.rasterize import face_index_map, rasterize
from ugrid_fixtures import make_ugrid_map


DAY = np.datetime64("2026-01-01")


def test_find_map_files_variants(tmp_path):
    files = make_ugrid_map(tmp_path, 3, True, [DAY], 4)
    (tmp_path / "sample_his.nc").touch()
    assert find_map_files(files[0]) == [files[0]]
    assert find_map_files(tmp_path) == files
    assert find_map_files(str(tmp_path / "sample_????_map.nc")) == files
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(DataPrepError, match="empty"):
        find_map_files(empty)


def test_partitioned_equals_single(tmp_path):
    times = DAY + np.arange(2).astype("timedelta64[h]")
    path = make_ugrid_map(tmp_path / "single", 1, False, times, 4)
    make_ugrid_map(tmp_path / "mpi", 3, True, times, 4)
    with open_map(path) as single, open_map(tmp_path / "mpi") as mpi:
        assert single.grid.n_face == mpi.grid.n_face == 12
        order_single = np.lexsort((single.grid.face_y, single.grid.face_x))
        order_mpi = np.lexsort((mpi.grid.face_y, mpi.grid.face_x))
        np.testing.assert_allclose(
            mpi.mesh2d_waterdepth.values[:, order_mpi],
            single.mesh2d_waterdepth.values[:, order_single],
        )
        np.testing.assert_array_equal(mpi.time.values, times)
        assert mesh_bounds(mpi) == (0, 0, 24, 8)
        assert median_face_size(mpi) == 4


def test_mixed_single_and_partitioned(tmp_path):
    path = make_ugrid_map(tmp_path / "single", 1, False, [DAY], 4)
    make_ugrid_map(tmp_path / "mpi", 3, True, [DAY], 4)
    spec = GridSpec(0, 8, 4, 6, 2)
    expected = [[7, 8, 9, 10, 0, 0], [1, 2, 3, 4, 0, 0]]
    for source in (path, tmp_path / "mpi"):
        with open_map(source) as uds:
            indices = face_index_map(uds.grid, spec)
            depth = rasterize(uds.mesh2d_waterdepth.values[0], indices)
            np.testing.assert_array_equal(depth, expected)


@pytest.mark.parametrize("partitions", [1, 3])
def test_open_map_filters_data_variables(tmp_path, partitions):
    make_ugrid_map(tmp_path, partitions, True, [DAY], 4)
    with open_map(tmp_path) as full, open_map(tmp_path, variables=["mesh2d_waterdepth"]) as filtered:
        assert "mesh2d_waterlevel" in full.obj
        assert "mesh2d_waterlevel" not in filtered.obj
        assert "mesh2d_flowelem_domain" in filtered.obj
        assert filtered.grid.n_face == full.grid.n_face
        np.testing.assert_array_equal(filtered.time, full.time)
        np.testing.assert_array_equal(filtered.mesh2d_waterdepth, full.mesh2d_waterdepth)


def test_time_intersection_partial():
    hr = DAY + np.arange(11).astype("timedelta64[h]")
    lr = DAY + (30 * np.arange(13)).astype("timedelta64[m]")
    hi, li, times = common_times(hr, lr, tolerance_s=1)
    np.testing.assert_array_equal(hi, np.arange(7))
    np.testing.assert_array_equal(li, 2 * np.arange(7))
    np.testing.assert_array_equal(times, hr[:7])


def test_time_intersection_within_tolerance():
    hr = DAY + (5 * np.arange(3)).astype("timedelta64[s]")
    lr = hr + np.array([500, -500, 510]).astype("timedelta64[ms]")
    hi, li, times = common_times(hr, lr, tolerance_s=0.5)
    np.testing.assert_array_equal(hi, [0, 1])
    np.testing.assert_array_equal(li, [0, 1])
    np.testing.assert_array_equal(times, hr[:2])


def test_time_intersection_none():
    hr = DAY + np.arange(2).astype("timedelta64[D]")
    lr = hr + np.timedelta64(7, "D")
    with pytest.raises(DataPrepError) as error:
        common_times(hr, lr, tolerance_s=1)
    for date in (*hr, *lr):
        assert str(date) in str(error.value)


def test_select_time_indices():
    times = DAY + np.arange(7).astype("timedelta64[h]")
    np.testing.assert_array_equal(select_time_indices(7, stride=3), [0, 3, 6])
    np.testing.assert_array_equal(
        select_time_indices(7, stride=2, time_range=(times[1], times[5]), times=times),
        [1, 3, 5],
    )
