from collections.abc import Callable, Iterable, Iterator
import contextlib
from glob import glob
import logging
import os
from pathlib import Path

import netCDF4
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from floodsr.data.scale import ModelSpec, check_ckpt_compat, scale_from_dx
from floodsr.data.transforms import Normalizer
from floodsr.engine.checkpoint import load_checkpoint, model_from_checkpoint
from floodsr.errors import CompatibilityError, DataPrepError
from floodsr.io.dflowfm import find_map_files, median_face_size, mesh_bounds, open_map
from floodsr.io.gridnc import GridNcReader, GridNcWriter, GridSpec
from floodsr.io.png import depth_to_rgb, read_png, rgb_to_depth, write_png
from floodsr.io.rasterize import aligned_grids, face_index_map, rasterize
from floodsr.models.base import SRModel
from floodsr.registry import get_model_cls

log = logging.getLogger(__name__)

DEFAULT_SOURCE_VARIABLES = {"depth": "mesh2d_waterdepth"}
_NAME_ATTRS = {"dx", "dy", "x0", "y_top"}


def resolve_device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        log.warning("CUDA not available, falling back to cpu")
        return torch.device("cpu")
    return torch.device(name)


def amp_dtype(device: torch.device, amp: bool) -> torch.dtype | None:
    if not amp or device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocast_ctx(device: torch.device, amp: bool):
    dtype = amp_dtype(device, amp)
    return torch.autocast(device.type, dtype=dtype) if dtype is not None else contextlib.nullcontext()


def pad_to_multiple(x: torch.Tensor, multiple: int) -> torch.Tensor:
    h, w = x.shape[-2:]
    ph, pw = -h % multiple, -w % multiple
    if not (ph or pw):
        return x
    mode = "reflect" if ph < h and pw < w else "replicate"
    return F.pad(x, (0, pw, 0, ph), mode=mode)


def forward_padded(model: SRModel, x: torch.Tensor, multiple: int) -> torch.Tensor:
    h, w = x.shape[-2:]
    out = model(pad_to_multiple(x, multiple))
    return out[..., : h * model.scale, : w * model.scale]


def _ramp(n: int, edge: int) -> np.ndarray:
    window = np.ones(n, dtype=np.float32)
    edge = min(edge, n // 2)
    if edge:
        up = (np.arange(edge, dtype=np.float32) + 0.5) / edge
        window[:edge] = up
        window[n - edge :] = np.minimum(window[n - edge :], up[::-1])
    return window


def _starts(n: int, tile: int, stride: int) -> list[int]:
    return [0] if n <= tile else [*range(0, n - tile, stride), n - tile]


@torch.no_grad()
def predict_array(
    model: SRModel,
    lr: np.ndarray,
    *,
    scale: int,
    tile_lr: int,
    overlap: int,
    multiple: int,
    device: torch.device,
    amp: bool,
) -> np.ndarray:
    c, h, w = lr.shape
    tile = max(tile_lr // multiple * multiple, multiple)
    if not 0 <= overlap < tile:
        raise ValueError(f"overlap must be in [0, {tile}), got {overlap}")
    x = pad_to_multiple(torch.from_numpy(np.nan_to_num(lr, nan=0.0).astype(np.float32))[None], multiple)
    ph, pw = x.shape[-2:]
    th, tw = min(tile, ph), min(tile, pw)
    window = np.outer(_ramp(th * scale, overlap * scale), _ramp(tw * scale, overlap * scale))
    out = np.zeros((c, ph * scale, pw * scale), dtype=np.float32)
    weight = np.zeros((ph * scale, pw * scale), dtype=np.float32)
    for y0 in _starts(ph, th, th - overlap):
        for x0 in _starts(pw, tw, tw - overlap):
            patch = x[..., y0 : y0 + th, x0 : x0 + tw].to(device)
            with autocast_ctx(device, amp):
                sr = model(patch)
            ys, xs = slice(y0 * scale, (y0 + th) * scale), slice(x0 * scale, (x0 + tw) * scale)
            out[:, ys, xs] += sr[0].float().cpu().numpy() * window
            weight[ys, xs] += window
    return (out / weight)[:, : h * scale, : w * scale]


def _is_grid_nc(path: Path) -> bool:
    with netCDF4.Dataset(path) as ds:
        return {"x", "y", "time"} <= set(ds.variables) and "mesh2d" not in ds.variables


def _input_kind(source: str) -> str:
    path = Path(source).expanduser()
    if path.is_dir():
        if any(path.glob("*.png")):
            return "png"
        return "dflowfm"
    if path.suffix.lower() == ".png":
        return "png"
    if path.is_file() and path.suffix == ".nc":
        return "grid" if _is_grid_nc(path) else "dflowfm"
    if glob(str(path)):
        return "dflowfm"
    raise DataPrepError(f"infer input not found: {source}")


def _reject_overwriting_input(kind: str, source: str, output: str) -> None:
    def resolved(p) -> Path:
        return Path(p).expanduser().resolve()

    inputs = [resolved(source)]
    if kind == "dflowfm":
        inputs += [resolved(f) for f in find_map_files(source)]
    elif kind == "png" and Path(source).expanduser().is_dir():
        inputs += [resolved(f) for f in Path(source).expanduser().glob("*.png")]
    if resolved(output) in inputs:
        raise ValueError(f"infer output {output} is also an input, choose another output path")


def _make_predict(model: SRModel, spec: ModelSpec, normalizer: Normalizer, cfg, device: torch.device) -> Callable:
    multiple = get_model_cls(spec.name).input_multiple(**spec.hparams)

    def run(lr: np.ndarray) -> np.ndarray:
        sr = predict_array(
            model,
            normalizer.normalize(lr),
            scale=spec.scale,
            tile_lr=int(cfg.infer.tile_lr),
            overlap=int(cfg.infer.overlap),
            multiple=multiple,
            device=device,
            amp=bool(cfg.system.amp),
        )
        return normalizer.denormalize(sr)

    return run


def _upsample_mask(valid: np.ndarray, scale: int) -> np.ndarray:
    return np.repeat(np.repeat(valid, scale, axis=0), scale, axis=1)


def _hr_valid_from(path: str, hr_spec: GridSpec) -> np.ndarray:
    source = Path(path).expanduser()
    if source.is_file() and source.suffix == ".nc" and _is_grid_nc(source):
        with GridNcReader(source) as reader:
            if reader.spec != hr_spec:
                raise CompatibilityError(f"infer.hr_mask grid {reader.spec} does not match the SR grid {hr_spec}")
            return ~np.isnan(reader.read(0)).any(0)
    return face_index_map(open_map(source, variables=[]).grid, hr_spec) >= 0


def _hr_mask(cfg, hr_spec: GridSpec) -> np.ndarray | None:
    path = cfg.infer.get("hr_mask")
    return None if not path else _hr_valid_from(path, hr_spec)


def _write_sr(
    out: Path,
    lr_spec: GridSpec,
    times: np.ndarray,
    variables: list[str],
    frames: Iterable[np.ndarray],
    predict: Callable,
    scale: int,
    hr_valid: np.ndarray | None,
    attrs: dict,
) -> Path:
    partial = out.with_name(out.name + ".partial")
    try:
        with GridNcWriter(partial, lr_spec.refine(scale), variables, times, attrs) as writer:
            for t, lr in enumerate(tqdm(frames, total=len(times), desc="infer", disable=len(times) < 2)):
                sr = predict(lr)
                valid = _upsample_mask(~np.isnan(lr).any(0), scale) if hr_valid is None else hr_valid
                sr[:, ~valid] = np.nan
                writer.write(t, {name: sr[i] for i, name in enumerate(variables)})
        os.replace(partial, out)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return out


def _out_attrs(ckpt_path: str, spec: ModelSpec, extra: dict | None = None) -> dict:
    attrs = {k: v for k, v in (extra or {}).items() if k not in _NAME_ATTRS}
    return {**attrs, "model": spec.name, "checkpoint": str(ckpt_path), "scale": spec.scale}


def _infer_grid(cfg, ckpt, spec, predict) -> Path:
    variables = list(ckpt["variables"])
    with GridNcReader(Path(cfg.input).expanduser()) as reader:
        file_vars = variables if set(variables) <= set(reader.variables) else reader.variables
        data_scale = scale_from_dx(ckpt["dx_hr"], reader.spec.dx)
        check_ckpt_compat(ckpt, data_scale=data_scale, data_channels=len(file_vars), variables=file_vars)
        hr_valid = _hr_mask(cfg, reader.spec.refine(spec.scale))
        frames = (reader.read(t, variables=variables) for t in range(len(reader.times)))
        return _write_sr(
            Path(cfg.output), reader.spec, reader.times, variables, frames, predict, spec.scale, hr_valid,
            _out_attrs(cfg.ckpt, spec, reader.attrs),
        )


def _source_variables(ckpt) -> dict[str, str]:
    cfg_vars = (ckpt.get("cfg") or {}).get("data", {}).get("variables")
    mapping = dict(cfg_vars) if cfg_vars else DEFAULT_SOURCE_VARIABLES
    unknown = [v for v in ckpt["variables"] if v not in mapping]
    if unknown:
        raise CompatibilityError(f"checkpoint variables {unknown} have no D-Flow FM source variable, known: {sorted(mapping)}")
    return {v: mapping[v] for v in ckpt["variables"]}


def _crs_string(grid) -> str | None:
    crs = getattr(grid, "crs", None)
    return None if crs is None else crs.to_string()


def _infer_dflowfm(cfg, ckpt, spec, predict) -> Path:
    dx_hr = ckpt["dx_hr"]
    sources = _source_variables(ckpt)
    variables = list(sources)
    uds = open_map(cfg.input, variables=list(sources.values()))
    hr_spec, lr_spec = aligned_grids(mesh_bounds(uds), dx_hr, spec.scale, _crs_string(uds.grid))
    face = median_face_size(uds)
    if abs(face - lr_spec.dx) > 0.5 * lr_spec.dx:
        log.warning("median face size %.3g deviates from checkpoint LR dx %.3g", face, lr_spec.dx)
    index_map = face_index_map(uds.grid, lr_spec)
    hr_valid = _hr_mask(cfg, hr_spec)

    def frames() -> Iterator[np.ndarray]:
        for t in range(uds.obj.sizes["time"]):
            planes = [rasterize(uds.obj[name].isel(time=t).values, index_map) for name in sources.values()]
            yield np.stack([np.where(p < 0, 0.0, p) for p in planes]).astype(np.float32)

    times = uds.obj["time"].values
    attrs = _out_attrs(cfg.ckpt, spec, {"source": str(cfg.input)})
    return _write_sr(Path(cfg.output), lr_spec, times, variables, frames(), predict, spec.scale, hr_valid, attrs)


def _png_codec(ckpt, spec: ModelSpec, normalizer: Normalizer):
    if normalizer.kind == "png":
        check_ckpt_compat(ckpt, data_scale=spec.scale, data_channels=3, variables=["r", "g", "b"])
        return (lambda rgb: rgb.astype(np.float32)), (lambda sr: np.rint(np.clip(sr, 0, 255)).astype(np.uint8))
    cmap = ((ckpt.get("cfg") or {}).get("data") or {}).get("colormap")
    if not cmap:
        raise CompatibilityError("checkpoint was trained on depth grids, not colormap PNGs; PNG input needs data.colormap")
    check_ckpt_compat(ckpt, data_scale=spec.scale, data_channels=1, variables=["depth"])
    return (
        lambda rgb: rgb_to_depth(rgb, cmap["name"], cmap["vmin"], cmap["vmax"]),
        lambda sr: depth_to_rgb(sr, cmap["name"], cmap["vmin"], cmap["vmax"]),
    )


def _write_png_atomic(path: Path, arr: np.ndarray) -> None:
    partial = path.with_name(path.stem + ".partial.png")
    try:
        write_png(partial, arr)
        os.replace(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def _infer_png(cfg, ckpt, spec, normalizer, predict) -> Path:
    source, target = Path(cfg.input).expanduser(), Path(cfg.output)
    to_input, to_png = _png_codec(ckpt, spec, normalizer)
    files = sorted(source.glob("*.png")) if source.is_dir() else [source]
    single = source.is_file() and target.suffix.lower() == ".png"
    for path in tqdm(files, desc="infer", disable=len(files) < 2):
        _write_png_atomic(target if single else target / path.name, to_png(predict(to_input(read_png(path)))))
    return target


def infer(cfg) -> Path:
    if not cfg.get("output"):
        raise ValueError("infer needs output=<path>")
    kind = _input_kind(cfg.input)
    _reject_overwriting_input(kind, cfg.input, cfg.output)
    ckpt = load_checkpoint(cfg.ckpt)
    model, spec = model_from_checkpoint(ckpt)
    normalizer = Normalizer.from_dict(ckpt["normalizer"])
    if kind != "png" and (ckpt.get("dx_hr") is None or normalizer.kind != "depth"):
        raise CompatibilityError("checkpoint was trained on png data; grid input needs a grid checkpoint")
    device = resolve_device(cfg.system.device)
    predict = _make_predict(model.to(device).eval(), spec, normalizer, cfg, device)
    if kind == "png":
        return _infer_png(cfg, ckpt, spec, normalizer, predict)
    return (_infer_grid if kind == "grid" else _infer_dflowfm)(cfg, ckpt, spec, predict)
