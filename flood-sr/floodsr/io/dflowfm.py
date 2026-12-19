from collections.abc import Sequence
from glob import glob
from pathlib import Path
import re

import netCDF4
import numpy as np
import xarray as xr
import xugrid as xu

from floodsr.errors import DataPrepError


_PARTITION_SUFFIX = re.compile(r"_(\d{4})_map\.nc$")
_DOMAIN = "mesh2d_flowelem_domain"
_GLOBAL_FACE_NUMBER = "mesh2d_flowelem_globalnr"


def find_map_files(path: str | Path) -> list[Path]:
    source = Path(path)
    if source.is_file():
        return [source]
    candidates = source.glob("*_map.nc") if source.is_dir() else map(Path, glob(str(source)))
    files = sorted(candidate for candidate in candidates if candidate.is_file())
    if not files:
        raise DataPrepError(f"No map files found at {source}")
    return files


def _open_mesh(path: Path, variables: Sequence[str] | None) -> xu.UgridDataset:
    ds = xr.open_dataset(path, cache=False)
    try:
        if "mesh2d" not in ds.ugrid_roles.topology:
            raise DataPrepError(f"{path} has no mesh2d topology")
        grid = xu.Ugrid2d.from_dataset(ds, "mesh2d")
        uds = xu.UgridDataset(ds, grid)
        names = [
            name for name, var in uds.obj.data_vars.items()
            if grid.dims.intersection(var.dims) or var.dims == ("time",)
        ]
        if variables is not None:
            missing = set(variables).difference(names)
            if missing:
                raise DataPrepError(f"{path} is missing mesh variables {', '.join(sorted(missing))}")
            keep = {*variables, _DOMAIN, _GLOBAL_FACE_NUMBER}
            names = [name for name in names if name in keep]
            names.extend(
                name for name, coord in uds.obj.coords.items()
                if name == "time" or grid.dims.intersection(coord.dims)
            )
        mesh = xu.UgridDataset(uds.obj[names], grid)
        mesh.obj.set_close(ds.close)
        return mesh
    except BaseException:
        ds.close()
        raise


def open_map(path: str | Path, variables: Sequence[str] | None = None) -> xu.UgridDataset:
    files = find_map_files(path)
    if len(files) == 1:
        return _open_mesh(files[0], variables)

    partitions = []
    reference_time = None
    seen = set()
    for file in files:
        suffix = _PARTITION_SUFFIX.search(file.name)
        if suffix is None:
            raise DataPrepError(f"Expected a partition filename ending in _NNNN_map.nc: {file}")
        partition = int(suffix[1])
        if partition in seen:
            raise DataPrepError(f"Duplicate partition number {partition} in {file}")
        seen.add(partition)
        with _open_mesh(file, variables) as uds:
            times = uds.obj.get("time")
            times = times.values if times is not None else None
            if file == files[0]:
                reference_time = times
            elif not np.array_equal(reference_time, times):
                raise DataPrepError(f"Partition time coordinates differ between {files[0]} and {file}")
            dim = uds.grid.face_dimension
            if _DOMAIN not in uds.obj or uds.obj[_DOMAIN].dims != (dim,):
                raise DataPrepError(f"{file} is missing {_DOMAIN} on {dim}")
            faces = np.flatnonzero(uds.obj[_DOMAIN].values == partition)
            if faces.size:
                grid, indices = uds.grid.topology_subset(faces, return_index=True)
                obj = uds.obj.load().isel(indices, missing_dims="ignore")
                partitions.append(xu.UgridDataset(obj, grid))
    if not partitions:
        raise DataPrepError(f"No owned mesh2d faces found at {path}")
    return xu.merge_partitions(partitions)


def common_times(
    t_hr: np.ndarray, t_lr: np.ndarray, tolerance_s: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hr = np.asarray(t_hr, dtype="datetime64[ns]")
    lr = np.asarray(t_lr, dtype="datetime64[ns]")
    if not np.isfinite(tolerance_s) or tolerance_s < 0:
        raise ValueError(f"tolerance_s must be finite and nonnegative, got {tolerance_s}")
    for label, times in (("HR", hr), ("LR", lr)):
        if times.ndim != 1 or np.isnat(times).any() or np.any(times[1:] <= times[:-1]):
            raise DataPrepError(f"{label} timestamps must be one-dimensional and strictly increasing")

    tolerance_ns = tolerance_s * 1_000_000_000
    hr_ns = hr.astype(np.int64).tolist()
    lr_ns = lr.astype(np.int64).tolist()
    indices_hr, indices_lr = [], []
    i = j = 0
    while i < hr.size and j < lr.size:
        delta = hr_ns[i] - lr_ns[j]
        if abs(delta) <= tolerance_ns:
            indices_hr.append(i)
            indices_lr.append(j)
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1

    if not indices_hr:
        hr_range = f"{hr[0]} to {hr[-1]}" if hr.size else "empty"
        lr_range = f"{lr[0]} to {lr[-1]}" if lr.size else "empty"
        raise DataPrepError(f"No common timestamps within {tolerance_s}s (HR {hr_range}, LR {lr_range})")
    hi = np.asarray(indices_hr, dtype=np.intp)
    li = np.asarray(indices_lr, dtype=np.intp)
    return hi, li, hr[hi]


def select_time_indices(
    n: int, stride: int = 1, time_range: tuple | None = None, times: np.ndarray | None = None
) -> np.ndarray:
    if stride < 1:
        raise ValueError(f"stride must be positive, got {stride}")
    indices = np.arange(n, dtype=np.intp)
    if time_range is not None:
        stamps = np.asarray(times, dtype="datetime64[ns]")
        if stamps.shape != (n,):
            raise DataPrepError(f"time_range requires {n} timestamps")
        start, end = time_range
        if start is not None:
            indices = indices[stamps[indices] >= np.datetime64(start, "ns")]
        if end is not None:
            indices = indices[stamps[indices] <= np.datetime64(end, "ns")]
    return indices[::stride]


def mesh_bounds(uds: xu.UgridDataset) -> tuple[float, float, float, float]:
    xmin, ymin, xmax, ymax = uds.grid.bounds
    return float(xmin), float(ymin), float(xmax), float(ymax)


def median_face_size(uds: xu.UgridDataset) -> float:
    return float(np.median(np.sqrt(uds.grid.area)))


def source_crs(path: str | Path) -> str | None:
    for file in find_map_files(path):
        with netCDF4.Dataset(file) as ds:
            projection = ds.variables.get("projected_coordinate_system")
            if projection is None:
                continue
            for attr in ("EPSG_code", "crs_wkt", "wkt"):
                value = getattr(projection, attr, None)
                if value is not None and (text := str(value).strip()):
                    return text
    return None
