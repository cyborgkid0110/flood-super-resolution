import logging
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf
from PIL import Image

from floodsr.config import CONFIG_DIR
from floodsr.data.manifest import Manifest
from floodsr.data.scale import scale_from_shapes
from floodsr.data.transforms import Normalizer
from floodsr.errors import DataPrepError
from floodsr.registry import get_preparer, register_preparer

log = logging.getLogger(__name__)

REPO_ROOT = CONFIG_DIR.parent.parent
MANIFEST_NAME = "manifest.yaml"
_EXTRACTED_MARK = ".extracted"
_MAX_LISTED = 10


def prepare(cfg) -> Path:
    out_dir = Path(cfg.paths.prepared_dir).expanduser() / cfg.data.name
    try:
        import floodsr.data.prepare_dflowfm  # noqa: F401  (registers the "dflowfm" preparer)
    except ImportError as err:
        import_error = err
    else:
        import_error = None
    try:
        preparer = get_preparer(cfg.data.source)
    except KeyError as err:
        raise err from import_error
    manifest = preparer(cfg.data, out_dir)
    path = out_dir / MANIFEST_NAME
    manifest.save(path)
    return path


def _resolve(base: Path, p: str | Path) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else base / p


def _extract(archive: Path, raw_dir: Path) -> None:
    mark = raw_dir / _EXTRACTED_MARK
    if mark.exists():
        log.info("archive already extracted in %s", raw_dir)
        return
    if not archive.exists():
        raise DataPrepError(f"archive not found: {archive}")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(raw_dir)
    mark.touch()


def _png_names(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise DataPrepError(f"image directory not found: {directory}")
    return {p.name: p for p in sorted(directory.glob("*.png"))}


def _image_hw(path: Path) -> tuple[int, int]:
    with Image.open(path) as img:
        w, h = img.size
    return h, w


def _log_unmatched(side: str, names: list[str]) -> None:
    if names:
        shown = ", ".join(names[:_MAX_LISTED])
        extra = f" (+{len(names) - _MAX_LISTED} more)" if len(names) > _MAX_LISTED else ""
        log.warning("%d %s-only files skipped: %s%s", len(names), side, shown, extra)


def _split_sizes(n: int, split_cfg: Mapping[str, Any]) -> dict[str, int]:
    counts = split_cfg.get("counts")
    if counts:
        sizes = {k: int(v) for k, v in counts.items()}
        if sum(sizes.values()) > n:
            raise DataPrepError(f"split counts {sizes} exceed the {n} available pairs")
        return sizes
    ratios = {k: float(v) for k, v in split_cfg["ratios"].items()}
    names = list(ratios)
    bounds = np.rint(np.cumsum([ratios[k] for k in names]) / sum(ratios.values()) * n).astype(int)
    bounds[-1] = n
    return {k: int(hi - lo) for k, lo, hi in zip(names, [0, *bounds[:-1]], bounds)}


def _split_pairs(pairs: list[dict], split_cfg: Mapping[str, Any]) -> dict[str, list[dict]]:
    if split_cfg.get("mode", "random") != "random":
        raise DataPrepError(f"png split mode must be 'random', got '{split_cfg['mode']}'")
    sizes = _split_sizes(len(pairs), split_cfg)
    order = np.random.default_rng(int(split_cfg["seed"])).permutation(len(pairs))
    splits, start = {}, 0
    for name, size in sizes.items():
        chosen = sorted(order[start : start + size])
        splits[name] = [pairs[i] for i in chosen]
        start += size
    return splits


@register_preparer("png")
def prepare_png(data_cfg, out_dir) -> Manifest:
    out_dir = Path(out_dir)
    if data_cfg.get("archive"):
        raw_dir = out_dir / "raw"
        _extract(_resolve(REPO_ROOT, data_cfg.archive), raw_dir)
        base = raw_dir
    else:
        base = REPO_ROOT
    hr_files, lr_files = _png_names(_resolve(base, data_cfg.hr_dir)), _png_names(_resolve(base, data_cfg.lr_dir))
    common = sorted(hr_files.keys() & lr_files.keys())
    if not common:
        raise DataPrepError(f"no common file names between {data_cfg.hr_dir} and {data_cfg.lr_dir}")
    unmatched_hr, unmatched_lr = sorted(hr_files.keys() - lr_files.keys()), sorted(lr_files.keys() - hr_files.keys())
    _log_unmatched("HR", unmatched_hr)
    _log_unmatched("LR", unmatched_lr)

    scale = scale_from_shapes((n, _image_hw(hr_files[n]), _image_hw(lr_files[n])) for n in common)
    pairs = [{"name": Path(n).stem, "hr": str(hr_files[n]), "lr": str(lr_files[n])} for n in common]

    colormap = OmegaConf.to_container(data_cfg.colormap) if data_cfg.get("colormap") else None
    if colormap:
        normalizer, channels, variables = Normalizer("depth", float(colormap["vmax"])), 1, ["depth"]
    else:
        normalizer, channels, variables = Normalizer("png", 255.0), 3, ["r", "g", "b"]
    return Manifest(
        source="png",
        scale=scale,
        channels=channels,
        variables=variables,
        normalizer=normalizer.to_dict(),
        splits=_split_pairs(pairs, data_cfg.split),
        meta={"colormap": colormap, "unmatched_hr": unmatched_hr, "unmatched_lr": unmatched_lr},
    )
