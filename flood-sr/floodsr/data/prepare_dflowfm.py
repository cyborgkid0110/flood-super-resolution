from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import logging
from pathlib import Path
import re
from tempfile import TemporaryDirectory, TemporaryFile

import netCDF4
import numpy as np
import xarray as xr
import xugrid as xu

from floodsr.config import CONFIG_DIR
from floodsr.data.manifest import Manifest
from floodsr.data.scale import scale_from_dx
from floodsr.data.transforms import Normalizer
from floodsr.errors import DataPrepError
from floodsr.io.dflowfm import (
    common_times,
    find_map_files,
    median_face_size,
    mesh_bounds,
    open_map,
    select_time_indices,
)
from floodsr.io.gridnc import GridNcReader, GridNcWriter
from floodsr.io.rasterize import aligned_grids, face_index_map, rasterize
from floodsr.registry import register_preparer

log = logging.getLogger(__name__)


@dataclass
class _Map:
    mesh: xu.UgridDataset
    times: np.ndarray
    parts: list[tuple[xu.UgridDataset, slice | np.ndarray, slice | np.ndarray]]

    def raster(self, name: str, t: int, face_map: np.ndarray) -> np.ndarray:
        values = np.empty(self.mesh.grid.n_face, dtype=np.float32)
        for part, local, merged in self.parts:
            values[merged] = part.obj[name].isel(time=t).values[local]
        return rasterize(values, face_map)


def _open_source(stack: ExitStack, files: list[Path], variables: list[str]) -> _Map:
    parts = [stack.enter_context(open_map(file, variables=variables)) for file in files]
    for file, part in zip(files, parts):
        dim = part.grid.face_dimension
        if "time" not in part.obj.coords or any(
            set(part.obj[name].dims) != {"time", dim} for name in variables
        ):
            raise DataPrepError(f"{file}: expected time and face dimensions on {variables}")
    times = parts[0].obj.time.values
    if len(parts) == 1:
        return _Map(parts[0], times, [(parts[0], slice(None), slice(None))])

    # The MPI reader loads data during merge. Merge only the topology and lookup indices.
    meshes = []
    seen = set()
    for index, (file, part) in enumerate(zip(files, parts)):
        suffix = re.search(r"_(\d{4})_map\.nc$", file.name)
        if suffix is None or int(suffix[1]) in seen:
            raise DataPrepError(f"{file}: expected a unique _NNNN_map.nc partition filename")
        owner = int(suffix[1])
        seen.add(owner)
        if not np.array_equal(part.obj.time.values, times):
            raise DataPrepError(f"Partition time coordinates differ between {files[0]} and {file}")
        domain = part.obj.get("mesh2d_flowelem_domain")
        if domain is None or domain.dims != (part.grid.face_dimension,):
            raise DataPrepError(f"{file}: missing mesh2d_flowelem_domain on the face dimension")
        faces = np.flatnonzero(domain.values == owner)
        if faces.size:
            grid = part.grid.topology_subset(faces)
            dim = grid.face_dimension
            indices = xr.Dataset({"part": (dim, np.full_like(faces, index)), "face": (dim, faces)})
            meshes.append(xu.UgridDataset(indices, grid))
    if not meshes:
        raise DataPrepError(f"No owned mesh2d faces found in {files[0].parent}")

    mesh = xu.merge_partitions(meshes)
    part_index, face_index = mesh.obj.part.values, mesh.obj.face.values
    lookups = []
    for index, part in enumerate(parts):
        merged = np.flatnonzero(part_index == index)
        if merged.size:
            lookups.append((part, face_index[merged], merged))
    return _Map(mesh, times, lookups)


def _spacing(cfg) -> tuple[float, int]:
    scale = cfg.get("scale")
    if scale is not None and (type(scale) is not int or scale < 2):
        raise DataPrepError(f"scale must be an integer >= 2, got {scale}")
    try:
        dx_hr = float(cfg["dx_hr"])
        raw_dx_lr = cfg.get("dx_lr")
        if raw_dx_lr is None and scale is None:
            raise DataPrepError("Specify scale or dx_lr")
        dx_lr = dx_hr * scale if raw_dx_lr is None else float(raw_dx_lr)
        inferred_scale = scale_from_dx(dx_hr, dx_lr)
    except (KeyError, TypeError, ValueError, OverflowError) as err:
        raise DataPrepError(f"Invalid dx_hr or dx_lr: {err}") from err
    if scale is not None and scale != inferred_scale:
        raise DataPrepError(f"scale={scale} conflicts with dx_lr={dx_lr} at dx_hr={dx_hr}")
    return dx_hr, inferred_scale


def _bounds(hr: _Map, lr: _Map) -> tuple[float, float, float, float]:
    hx0, hy0, hx1, hy1 = mesh_bounds(hr.mesh)
    lx0, ly0, lx1, ly1 = mesh_bounds(lr.mesh)
    return max(hx0, lx0), max(hy0, ly0), min(hx1, lx1), min(hy1, ly1)


def _source_crs(files: list[Path]) -> str | None:
    for path in dict.fromkeys(files):
        with netCDF4.Dataset(path) as ds:
            projection = ds.variables.get("projected_coordinate_system")
            epsg = getattr(projection, "EPSG_code", None)
            if epsg is not None and (code := str(epsg).strip()):
                return code
    return None


def _write_event(event, cfg, folder: Path, dx_hr: float, scale: int, variables: dict[str, str]) -> list[int]:
    hr_source, lr_source = (
        CONFIG_DIR.parent.parent / Path(event[side]).expanduser()
        for side in ("hr", "lr")
    )
    hr_files, lr_files = find_map_files(hr_source), find_map_files(lr_source)
    raw_variables = list(dict.fromkeys(variables.values()))
    with ExitStack() as stack:
        hr = _open_source(stack, hr_files, raw_variables)
        lr = hr if hr_files == lr_files else _open_source(stack, lr_files, raw_variables)
        time = cfg.get("time") or {}
        hi, li, times = common_times(hr.times, lr.times, time.get("tolerance_s", 1))
        selected = select_time_indices(len(times), time.get("stride", 1), time.get("range"), times)
        if not selected.size:
            raise DataPrepError("No common timestamps selected by time.range and time.stride")

        crs = cfg.get("crs")
        crs = str(crs) if crs is not None else _source_crs(hr_files + lr_files)
        bounds = cfg.get("bbox")
        if bounds is None:
            bounds = _bounds(hr, lr)
        hr_spec, lr_spec = aligned_grids(bounds, dx_hr, scale, crs)
        for source, spec, side in ((hr, hr_spec, "HR"), (lr, lr_spec, "LR")):
            median = median_face_size(source.mesh)
            if abs(median - spec.dx) / spec.dx > 0.5:
                log.warning(
                    "%s %s median face size %.3g differs from dx %.3g by more than 50%%",
                    event["name"], side, median, spec.dx,
                )
        hr_index = face_index_map(hr.mesh.grid, hr_spec)
        lr_index = face_index_map(lr.mesh.grid, lr_spec)
        threshold = (cfg.get("sampling") or {}).get("wet_threshold", 0.01)
        drop_dry = time.get("drop_initial_dry", True)
        start = None
        warned: set[str] = set()
        attrs = {
            "variable_map": {raw: name for name, raw in variables.items()},
            "rasterize_method": "face_containment",
        }
        for offset, index in enumerate(selected):
            hr_values = _raster_at(hr, hi[index], hr_index, variables, event["name"], "HR", warned)
            if start is None:
                if drop_dry and not np.any(hr_values["depth"] >= threshold):
                    continue
                start = offset
                write_times = times[selected[start:]]
                hr_writer = stack.enter_context(GridNcWriter(
                    folder / "hr.nc", hr_spec, list(variables), write_times, dict(attrs, source=str(hr_source)),
                ))
                lr_writer = stack.enter_context(GridNcWriter(
                    folder / "lr.nc", lr_spec, list(variables), write_times, dict(attrs, source=str(lr_source)),
                ))
            lr_values = _raster_at(lr, li[index], lr_index, variables, event["name"], "LR", warned)
            if "coverage" not in warned:
                hr_nan = np.isnan(hr_values["depth"]).mean()
                lr_nan = np.isnan(lr_values["depth"]).mean()
                if abs(hr_nan - lr_nan) > 0.05:
                    log.warning(
                        "%s NaN fractions differ: HR %.1f%%, LR %.1f%%",
                        event["name"], 100 * hr_nan, 100 * lr_nan,
                    )
                    warned.add("coverage")
            hr_writer.write(offset - start, hr_values)
            lr_writer.write(offset - start, lr_values)
        if start is None:
            raise DataPrepError("All selected timesteps are dry; disable time.drop_initial_dry to keep them")
    return list(range(len(selected) - start))


def _raster_at(
    source: _Map, t: int, indices: np.ndarray, variables: dict[str, str],
    event: str, side: str, warned: set[str],
) -> dict[str, np.ndarray]:
    values = {name: source.raster(raw, t, indices) for name, raw in variables.items()}
    depth = values["depth"]
    if side not in warned and np.any(depth < 0):
        log.warning("%s %s contains negative depths; clamping them to zero", event, side)
        warned.add(side)
    np.maximum(depth, 0, out=depth)
    return values


def _splits(entries: list[dict], events: list, cfg) -> dict[str, list[dict]]:
    mode = cfg.get("mode", "by_event")
    if mode == "by_event":
        result = defaultdict(list)
        for entry, event in zip(entries, events):
            split = event.get("split")
            if not isinstance(split, str) or not split:
                raise DataPrepError(f"{event['name']}: by_event requires an event split")
            result[split].append(entry)
        return dict(result)
    if mode not in ("by_time", "random"):
        raise DataPrepError(f"Unknown D-Flow FM split mode: {mode}")
    ratios = cfg.get("ratios") or {"train": 0.7, "val": 0.3}
    cumulative = np.cumsum(list(ratios.values()), dtype=float)
    if not np.isfinite(cumulative).all() or cumulative[-1] <= 0 or min(ratios.values()) < 0:
        raise DataPrepError("split.ratios must be finite and nonnegative, with a positive sum")
    groups = [[(i, t) for t in entry["t_indices"]] for i, entry in enumerate(entries)]
    if mode == "random":
        pairs = [pair for group in groups for pair in group]
        order = np.random.default_rng(cfg.get("seed", 42)).permutation(len(pairs))
        groups = [[pairs[i] for i in order]]
    result = {split: defaultdict(list) for split in ratios}
    for group in groups:
        ends = np.rint(cumulative / cumulative[-1] * len(group)).astype(int)
        for split, start, end in zip(ratios, [0, *ends[:-1]], ends):
            for entry_index, t in group[start:end]:
                result[split][entry_index].append(t)
    return {
        split: [dict(entries[i], t_indices=sorted(indices)) for i, indices in sorted(by_entry.items())]
        for split, by_entry in result.items()
    }


def _auto_depth_scale(train: list[dict], scratch: Path) -> float:
    samples = [(entry["hr"], t) for entry in train for t in entry["t_indices"]]
    if not samples:
        raise DataPrepError("Automatic depth_scale requires training timesteps")
    selected = np.linspace(0, len(samples) - 1, min(50, len(samples)), dtype=int)
    by_path: dict[str, list[int]] = defaultdict(list)
    for index in selected:
        path, t = samples[index]
        by_path[path].append(t)
    with TemporaryFile(dir=scratch) as finite_values:
        for path, indices in by_path.items():
            with GridNcReader(path) as reader:
                for t in indices:
                    depth = reader.read(t, variables=["depth"])
                    depth[np.isfinite(depth)].tofile(finite_values)
        if not finite_values.tell():
            raise DataPrepError("Automatic depth_scale requires finite training depths")
        depths = np.memmap(finite_values, dtype=np.float32, mode="r+")
        scale = float(np.percentile(depths, 99.9, overwrite_input=True))
        del depths
    if scale == 0:
        log.warning("Training depth percentile is zero; using depth_scale=1")
        return 1.0
    return scale


@register_preparer("dflowfm")
def prepare_dflowfm(data_cfg, out_dir) -> Manifest:
    dx_hr, scale = _spacing(data_cfg)
    variables = dict(data_cfg.get("variables", {"depth": "mesh2d_waterdepth"}))
    if not variables.get("depth"):
        raise DataPrepError("variables must map depth to a D-Flow FM face variable")
    events = list(data_cfg.get("events") or [])
    names = [event["name"] for event in events]
    if not names or len(set(names)) != len(names) or any(
        not name or name in (".", "..") or "/" in name or "\\" in name for name in names
    ):
        raise DataPrepError("Event names must be unique, nonempty directory names")
    norm = (data_cfg.get("normalize") or {}).get("depth_scale", "auto")
    if norm != "auto":
        try:
            norm = float(norm)
        except (TypeError, ValueError) as err:
            raise DataPrepError(f"Invalid depth_scale: {norm}") from err
        if not np.isfinite(norm) or norm <= 0:
            raise DataPrepError("depth_scale must be positive and finite")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dflowfm-", dir=out_dir) as tmp:
        scratch = Path(tmp)
        entries = []
        for event in events:
            name = event["name"]
            try:
                indices = _write_event(event, data_cfg, scratch / name, dx_hr, scale, variables)
            except (DataPrepError, ValueError) as err:
                raise DataPrepError(f"{name}: {err}") from err
            entries.append({
                "event": name, "t_indices": indices,
                "hr": str(scratch / name / "hr.nc"), "lr": str(scratch / name / "lr.nc"),
            })
        splits = _splits(entries, events, data_cfg.get("split") or {})
        if norm == "auto":
            norm = _auto_depth_scale(splits.get("train", []), scratch)
        for entry in entries:
            folder = out_dir / entry["event"]
            folder.mkdir(exist_ok=True)
            for side in ("hr", "lr"):
                (scratch / entry["event"] / f"{side}.nc").replace(folder / f"{side}.nc")
        for group in splits.values():
            for entry in group:
                for side in ("hr", "lr"):
                    entry[side] = str(out_dir / entry["event"] / f"{side}.nc")
    return Manifest(
        source="grid",
        scale=scale,
        channels=len(variables),
        variables=list(variables),
        normalizer=Normalizer("depth", norm).to_dict(),
        splits=splits,
        meta={"dx_hr": dx_hr},
    )
