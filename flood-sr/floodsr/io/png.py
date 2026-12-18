from functools import lru_cache
from pathlib import Path

from matplotlib import colormaps
import numpy as np
from PIL import Image

_LUT_CHUNK = 65536


@lru_cache(maxsize=32)
def _cmap_lut(cmap: str) -> np.ndarray:
    rgba = colormaps[cmap](np.linspace(0.0, 1.0, 256))
    return np.rint(rgba[:, :3] * 255.0).astype(np.uint8)


def read_png(path: str | Path) -> np.ndarray:
    with Image.open(path) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def write_png(path: str | Path, arr: np.ndarray) -> None:
    arr = np.asarray(arr)
    if arr.ndim != 3 or arr.dtype != np.uint8:
        raise ValueError(f"expected uint8 array (C, H, W), got {arr.dtype} {arr.shape}")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    channels = arr.shape[0]
    if channels == 1:
        img = Image.fromarray(arr[0], mode="L")
    elif channels == 3:
        img = Image.fromarray(arr.transpose(1, 2, 0), mode="RGB")
    elif channels == 4:
        img = Image.fromarray(arr.transpose(1, 2, 0), mode="RGBA")
    else:
        raise ValueError(f"unsupported channel count {channels}")
    img.save(out_path)


def depth_to_rgb(depth: np.ndarray, cmap: str, vmin: float, vmax: float) -> np.ndarray:
    if vmax <= vmin:
        raise ValueError(f"vmax ({vmax}) must be greater than vmin ({vmin})")
    d = np.asarray(depth, dtype=np.float32)
    if d.ndim == 3 and d.shape[0] == 1:
        d = d[0]
    elif d.ndim != 2:
        raise ValueError(f"expected depth shape (1, H, W) or (H, W), got {d.shape}")
    norm = np.clip((np.nan_to_num(d, nan=vmin) - vmin) / (vmax - vmin), 0.0, 1.0)
    idx = np.rint(norm * 255.0).astype(np.int32)
    rgb = _cmap_lut(cmap)[idx]
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def rgb_to_depth(rgb: np.ndarray, cmap: str, vmin: float, vmax: float) -> np.ndarray:
    if vmax <= vmin:
        raise ValueError(f"vmax ({vmax}) must be greater than vmin ({vmin})")
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[0] != 3:
        raise ValueError(f"expected rgb shape (3, H, W), got {arr.shape}")
    _, h, w = arr.shape
    lut = _cmap_lut(cmap).astype(np.float32)
    lut_norm2 = np.sum(lut * lut, axis=1)
    pixels = arr.transpose(1, 2, 0).reshape(-1, 3)
    idx = np.empty(pixels.shape[0], dtype=np.int32)
    for start in range(0, pixels.shape[0], _LUT_CHUNK):
        end = start + _LUT_CHUNK
        chunk = pixels[start:end].astype(np.float32)
        scores = lut_norm2[None, :] - 2.0 * (chunk @ lut.T)
        idx[start:end] = np.argmin(scores, axis=1)
    depth = vmin + (idx.astype(np.float32) / 255.0) * (vmax - vmin)
    return depth.reshape(1, h, w)
