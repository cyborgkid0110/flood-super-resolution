from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def default_polygon(ny: int, nx: int) -> list[tuple[float, float]]:
    # Non-rectangular polygon inset from corners so outside-domain NaNs exist.
    return [
        (0.20 * nx, 0.05 * ny),
        (0.85 * nx, 0.10 * ny),
        (0.95 * nx, 0.55 * ny),
        (0.75 * nx, 0.95 * ny),
        (0.15 * nx, 0.90 * ny),
        (0.05 * nx, 0.45 * ny),
    ]


def polygon_mask(ny: int, nx: int, vertices: Sequence[tuple[float, float]] | None = None) -> np.ndarray:
    if ny <= 0 or nx <= 0:
        raise ValueError(f"Grid dimensions must be positive, got ({ny}, {nx})")
    verts = list(default_polygon(ny, nx) if vertices is None else vertices)
    if len(verts) < 3:
        raise ValueError("Polygon needs at least 3 vertices")
    xs = np.arange(nx, dtype=np.float64) + 0.5
    ys = np.arange(ny, dtype=np.float64) + 0.5
    px, py = np.meshgrid(xs, ys)
    inside = np.zeros((ny, nx), dtype=bool)
    n = len(verts)
    for i in range(n):
        x1, y1 = verts[i]
        x2, y2 = verts[(i + 1) % n]
        cond = (y1 > py) != (y2 > py)
        denom = (y2 - y1) if y2 != y1 else 1e-12
        x_int = x1 + (py - y1) * (x2 - x1) / denom
        inside ^= cond & (px < x_int)
    return inside


def synthetic_depth_field(
    ny: int,
    nx: int,
    *,
    polygon: Sequence[tuple[float, float]] | None = None,
    max_depth: float = 1.5,
    dry_quantile: float = 0.4,
    seed: int = 0,
) -> np.ndarray:
    if max_depth < 0:
        raise ValueError(f"max_depth must be non-negative, got {max_depth}")
    if not (0.0 <= dry_quantile < 1.0):
        raise ValueError(f"dry_quantile must be in [0, 1), got {dry_quantile}")
    mask = polygon_mask(ny, nx, polygon)
    field = np.full((ny, nx), np.nan, dtype=np.float32)
    if not mask.any():
        return field
    u = (np.arange(nx, dtype=np.float64) + 0.5) / nx
    v = (np.arange(ny, dtype=np.float64) + 0.5) / ny
    uu, vv = np.meshgrid(u, v)
    rng = np.random.default_rng(seed)
    raw = (
        np.sin(2.0 * np.pi * uu) * np.cos(1.5 * np.pi * vv)
        + 0.6 * np.exp(-((uu - 0.55) ** 2 + (vv - 0.45) ** 2) / 0.08)
        + 0.05 * rng.standard_normal((ny, nx))
    )
    vals = raw[mask]
    cutoff = float(np.quantile(vals, dry_quantile))
    shifted = np.maximum(vals - cutoff, 0.0)
    peak = float(shifted.max())
    if peak > 0.0 and max_depth > 0.0:
        shifted = shifted * (max_depth / peak)
    else:
        shifted = np.zeros_like(shifted)
    field[mask] = shifted.astype(np.float32)
    return field


def block_mean_downsample(
    hr: np.ndarray,
    scale: int,
    *,
    min_valid_frac: float = 0.0,
) -> np.ndarray:
    if isinstance(scale, bool) or not isinstance(scale, int) or scale < 1:
        raise ValueError(f"scale must be a positive integer, got {scale!r}")
    if not (0.0 <= min_valid_frac <= 1.0):
        raise ValueError(f"min_valid_frac must be in [0, 1], got {min_valid_frac}")
    arr = np.asarray(hr)
    if arr.ndim < 2:
        raise ValueError(f"Expected at least 2D array, got shape {arr.shape}")
    ny, nx = arr.shape[-2], arr.shape[-1]
    if ny % scale != 0 or nx % scale != 0:
        raise ValueError(f"Spatial shape ({ny}, {nx}) not divisible by scale {scale}")
    out_dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float32
    lead = arr.shape[:-2]
    blocks = arr.astype(np.float64, copy=False).reshape(*lead, ny // scale, scale, nx // scale, scale)
    valid = np.isfinite(blocks)
    counts = valid.sum(axis=(-3, -1))
    sums = np.where(valid, blocks, 0.0).sum(axis=(-3, -1))
    min_count = max(1, int(np.ceil(min_valid_frac * scale * scale - 1e-12)))
    out = np.full((*lead, ny // scale, nx // scale), np.nan, dtype=np.float64)
    ok = counts >= min_count
    out[ok] = sums[ok] / counts[ok]
    return out.astype(out_dtype)
