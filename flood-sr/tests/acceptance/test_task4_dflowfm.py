import ast
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import xugrid as xu

from floodsr.errors import DataPrepError
from floodsr.io.dflowfm import (
    common_times,
    find_map_files,
    median_face_size,
    mesh_bounds,
    open_map,
    select_time_indices,
)
from floodsr.io.rasterize import aligned_grids, face_index_map, rasterize

_ACCEPTANCE_DIR = str(Path(__file__).resolve().parent)
if _ACCEPTANCE_DIR not in sys.path:
    sys.path.append(_ACCEPTANCE_DIR)
from helpers import block_mean_downsample, synthetic_depth_field

DAY = np.datetime64("2026-01-01")


def _write_quad_ugrid(
    out_dir: Path,
    field_2d: np.ndarray,
    dx: float,
    times: np.ndarray,
    *,
    partitions: int = 1,
    ghost: bool = False,
    drop_nan_faces: bool = False,
    empty_owner_partition: bool = False,
) -> Path | list[Path]:
    # Build a north-up quad mesh over [0, nx*dx] x [0, ny*dx] matching row 0 = north.
    out_dir.mkdir(parents=True, exist_ok=True)
    ny, nx = field_2d.shape
    x, y = np.meshgrid(np.arange(nx + 1, dtype=np.float64) * dx, np.arange(ny + 1, dtype=np.float64) * dx)
    ll = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)[:-1, :-1].ravel()
    nodes = ll[:, None] + [0, 1, nx + 2, nx + 1]
    full_grid = xu.Ugrid2d(x.ravel(), y.ravel(), -1, nodes, name="mesh2d")
    # Flip y so grid face order (south-to-north) matches north-up field_2d.
    depths_all = field_2d[::-1].ravel().astype(np.float32)
    cols_all = np.tile(np.arange(nx), ny)

    keep = np.isfinite(depths_all) if drop_nan_faces else np.ones(full_grid.n_face, dtype=bool)
    keep_idx = np.flatnonzero(keep)
    grid = full_grid.topology_subset(keep_idx)
    depths = depths_all[keep_idx]
    cols = cols_all[keep_idx]

    active_parts = partitions - 1 if (empty_owner_partition and partitions > 1) else partitions
    col_groups = np.array_split(np.arange(nx), active_parts)
    owners = np.empty(nx, dtype=np.int32)
    for pid, grp in enumerate(col_groups):
        owners[grp] = pid

    files = []
    for pid in range(partitions):
        if empty_owner_partition and pid == partitions - 1:
            # All faces in this partition are ghosts owned by partition 0.
            face_sel = np.flatnonzero(cols <= col_groups[0][-1])
        else:
            grp = col_groups[pid]
            margin = 1 if ghost else 0
            face_sel = np.flatnonzero((cols >= grp[0] - margin) & (cols <= grp[-1] + margin))
        part = grid.topology_subset(face_sel)
        ds = part.to_dataset()
        dim = part.face_dimension
        ds = ds.assign_coords(
            time=np.asarray(times, dtype="datetime64[ns]"),
            mesh2d_face_x=(dim, part.face_x, {"standard_name": "projection_x_coordinate"}),
            mesh2d_face_y=(dim, part.face_y, {"standard_name": "projection_y_coordinate"}),
        )
        ds["mesh2d"].attrs["face_coordinates"] = "mesh2d_face_x mesh2d_face_y"
        dom = owners[cols[face_sel]]
        vals = np.where(dom == pid, depths[face_sel], 999.0).astype(np.float32)
        ds["mesh2d_flowelem_domain"] = (dim, dom.astype("int32"))
        ds["mesh2d_flowelem_globalnr"] = (dim, (face_sel + 1).astype("int32"))
        series = np.stack([vals + np.float32(0.1 * t) for t in range(len(times))], axis=0)
        ds["mesh2d_waterdepth"] = (("time", dim), series)
        ds["mesh2d_waterdepth"].attrs.update(mesh="mesh2d", location="face")
        fname = "event_map.nc" if partitions == 1 else f"event_{pid:04d}_map.nc"
        p = out_dir / fname
        ds.to_netcdf(p)
        files.append(p)
    return files[0] if partitions == 1 else files


def test_io_never_imports_torch():
    import floodsr.io.dflowfm as mod

    io_dir = Path(mod.__file__).resolve().parent
    for py in sorted(io_dir.glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not any(a.name.startswith("torch") for a in node.names), py
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("torch"), py
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import sys, floodsr.io.dflowfm, floodsr.io.rasterize, floodsr.io.gridnc, floodsr.io.png; "
            "print('torch' in sys.modules)",
        ],
        text=True,
    ).strip()
    assert out == "False"


def test_time_intersection_tolerance_and_none_common_errors():
    hr = DAY + np.array([0, 3600, 7200, 10800], dtype="timedelta64[s]")
    lr = DAY + np.array([0, 1800, 3600, 5400, 7200], dtype="timedelta64[s]") + np.array(
        [0, 0, -400, 0, 501], dtype="timedelta64[ms]"
    )
    hi, li, common = common_times(hr, lr, tolerance_s=0.5)
    np.testing.assert_array_equal(hi, [0, 1])
    np.testing.assert_array_equal(li, [0, 2])
    np.testing.assert_array_equal(common, hr[[0, 1]])

    hr_disjoint = DAY + np.array([0, 2], dtype="timedelta64[h]")
    lr_disjoint = DAY + np.array([24, 48], dtype="timedelta64[h]")
    with pytest.raises(DataPrepError) as exc:
        common_times(hr_disjoint, lr_disjoint, tolerance_s=1.0)
    msg = str(exc.value)
    assert str(hr_disjoint[0]) in msg and str(hr_disjoint[-1]) in msg
    assert str(lr_disjoint[0]) in msg and str(lr_disjoint[-1]) in msg

    with pytest.raises(DataPrepError, match="empty"):
        common_times(np.array([], dtype="datetime64[ns]"), lr, tolerance_s=1.0)
    with pytest.raises(DataPrepError):
        common_times(np.array([DAY, DAY]), lr, tolerance_s=1.0)
    with pytest.raises(ValueError):
        common_times(hr, lr, tolerance_s=-1.0)


@pytest.mark.parametrize(
    "bounds",
    [
        (-12345.6, -67890.1, -12000.2, -67500.3),
        (930808.795, 4224223.926, 939815.672, 4231916.599),
    ],
)
@pytest.mark.parametrize("dx_hr", [0.5, 2.5])
@pytest.mark.parametrize("scale", [3, 4, 6])
def test_aligned_grids_negative_utm_and_non_integer_dx(bounds, dx_hr, scale):
    hr, lr = aligned_grids(bounds, dx_hr=dx_hr, scale=scale, crs="EPSG:32615")
    dx_lr = dx_hr * scale
    xmin, ymin, xmax, ymax = bounds
    lxmin, lymin, lxmax, lymax = lr.bounds
    assert lxmin <= xmin and lymin <= ymin
    assert lxmax >= xmax and lymax >= ymax
    assert np.isclose(lr.x0 / dx_lr, round(lr.x0 / dx_lr), atol=1e-9)
    assert np.isclose(lr.y_top / dx_lr, round(lr.y_top / dx_lr), atol=1e-9)
    assert lr.refine(scale) == hr
    assert hr.coarsen(scale) == lr
    assert np.isclose(hr.dx, dx_hr, rtol=1e-12)
    assert hr.crs == lr.crs == "EPSG:32615"
    assert np.all(np.diff(hr.y_centers()) < 0)


def test_hr_single_and_lr_partitioned_same_event(tmp_path):
    times = DAY + np.arange(3).astype("timedelta64[h]")
    # 12x16 LR grid (4m) with rightmost third dry (all-dry partition 2) and ghost cells poisoned with 999.
    lr_field = np.full((6, 9), 0.0, dtype=np.float32)
    lr_field[:, :6] = np.arange(1, 37, dtype=np.float32).reshape(6, 6) * 0.05
    hr_field = np.repeat(np.repeat(lr_field, 4, axis=0), 4, axis=1)

    hr_path = _write_quad_ugrid(tmp_path / "hr", hr_field, dx=1.0, times=times, partitions=1, ghost=False)
    _write_quad_ugrid(tmp_path / "lr", lr_field, dx=4.0, times=times, partitions=3, ghost=True)

    with open_map(hr_path) as hr_uds, open_map(tmp_path / "lr") as lr_uds:
        assert hr_uds.grid.n_face == hr_field.size
        assert lr_uds.grid.n_face == lr_field.size
        assert median_face_size(hr_uds) == pytest.approx(1.0)
        assert median_face_size(lr_uds) == pytest.approx(4.0)
        assert mesh_bounds(hr_uds) == mesh_bounds(lr_uds)

        hr_spec, lr_spec = aligned_grids(mesh_bounds(hr_uds), dx_hr=1.0, scale=4, crs=None)
        hr_imap = face_index_map(hr_uds.grid, hr_spec)
        lr_imap = face_index_map(lr_uds.grid, lr_spec)
        for t in range(len(times)):
            hr_r = rasterize(hr_uds.obj["mesh2d_waterdepth"].values[t], hr_imap)
            lr_r = rasterize(lr_uds.obj["mesh2d_waterdepth"].values[t], lr_imap)
            assert np.isfinite(hr_r).all() and np.isfinite(lr_r).all()
            assert (lr_r < 100.0).all()
            np.testing.assert_allclose(block_mean_downsample(hr_r, 4), lr_r, rtol=1e-6, atol=1e-6)


def test_partitioned_mesh_with_polygon_hole_and_empty_owner_partition(tmp_path):
    times = DAY + np.arange(2).astype("timedelta64[h]")
    field = synthetic_depth_field(12, 12, max_depth=1.5, seed=9)
    # Carve a 2x2 interior hole to mimic a building/channel gap.
    field[5:7, 5:7] = np.nan
    expected_valid = np.isfinite(field)

    _write_quad_ugrid(
        tmp_path / "mpi_hole",
        field,
        dx=4.0,
        times=times,
        partitions=4,
        ghost=True,
        drop_nan_faces=True,
        empty_owner_partition=True,
    )
    with open_map(tmp_path / "mpi_hole") as uds:
        assert uds.grid.n_face == int(expected_valid.sum())
        _, spec = aligned_grids((0.0, 0.0, 48.0, 48.0), dx_hr=4.0, scale=1, crs=None)
        imap = face_index_map(uds.grid, spec)
        out = rasterize(uds.obj["mesh2d_waterdepth"].values[0], imap)
        np.testing.assert_array_equal(np.isfinite(out), expected_valid)
        np.testing.assert_allclose(out[expected_valid], field[expected_valid], atol=1e-6)


def test_select_time_indices_and_error_paths(tmp_path):
    times = DAY + np.arange(6).astype("timedelta64[h]")
    with pytest.raises(DataPrepError):
        select_time_indices(6, stride=1, time_range=(times[0], times[3]), times=None)
    with pytest.raises(ValueError):
        select_time_indices(6, stride=0)
    with pytest.raises(DataPrepError):
        find_map_files(tmp_path / "missing_dir")
