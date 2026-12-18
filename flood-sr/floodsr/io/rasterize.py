from math import ceil, floor, isfinite

import numpy as np
import xugrid as xu

from floodsr.io.gridnc import GridSpec


def aligned_grids(
    bounds: tuple, dx_hr: float, scale: int, crs: str | None
) -> tuple[GridSpec, GridSpec]:
    if isinstance(scale, bool) or not isinstance(scale, int) or scale < 1:
        raise ValueError(f"scale must be an integer >= 1, got {scale}")
    dx_lr = dx_hr * scale
    if not isfinite(dx_lr) or dx_lr <= 0:
        raise ValueError(f"dx_hr must be finite and positive, got {dx_hr}")
    xmin, ymin, xmax, ymax = bounds
    if not all(map(isfinite, bounds)) or xmin >= xmax or ymin >= ymax:
        raise ValueError(f"bounds must have finite coordinates and positive area, got {bounds}")
    left, bottom = floor(xmin / dx_lr), floor(ymin / dx_lr)
    right, top = ceil(xmax / dx_lr), ceil(ymax / dx_lr)
    lr = GridSpec(left * dx_lr, top * dx_lr, dx_lr, right - left, top - bottom, crs)
    return lr.refine(scale), lr


def face_index_map(grid: xu.Ugrid2d, spec: GridSpec) -> np.ndarray:
    x = spec.x_centers()
    y = spec.y_centers()
    indices = np.empty((spec.ny, spec.nx), dtype=np.int64)
    rows = max(1, 262_144 // spec.nx)
    for start in range(0, spec.ny, rows):
        stop = min(start + rows, spec.ny)
        points = np.empty((stop - start, spec.nx, 2), dtype=np.float64)
        points[:, :, 0] = x
        points[:, :, 1] = y[start:stop, None]
        indices[start:stop] = grid.locate_points(points.reshape(-1, 2)).reshape(stop - start, spec.nx)
    return indices


def rasterize(values: np.ndarray, index_map: np.ndarray) -> np.ndarray:
    lookup = np.empty(len(values) + 1, dtype=np.float32)
    lookup[:-1] = values
    lookup[-1] = np.nan
    return lookup[index_map]
