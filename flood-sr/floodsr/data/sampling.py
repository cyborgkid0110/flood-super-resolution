import numpy as np


def _starts(n: int, patch: int) -> list[int]:
    if patch > n:
        raise ValueError(f"patch {patch} larger than image side {n}")
    starts = list(range(0, n - patch + 1, patch))
    if starts[-1] + patch < n:
        starts.append(n - patch)
    return starts


def fixed_tiles(ny: int, nx: int, patch: int) -> list[tuple[int, int]]:
    return [(y0, x0) for y0 in _starts(ny, patch) for x0 in _starts(nx, patch)]


def _integral(mask: np.ndarray) -> np.ndarray:
    ii = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int64)
    ii[1:, 1:] = mask.astype(np.int64).cumsum(0).cumsum(1)
    return ii


def _window_sums(ii: np.ndarray, patch: int) -> np.ndarray:
    return ii[patch:, patch:] - ii[:-patch, patch:] - ii[patch:, :-patch] + ii[:-patch, :-patch]


def _count(ii: np.ndarray, y0: int, x0: int, patch: int) -> int:
    return int(ii[y0 + patch, x0 + patch] - ii[y0, x0 + patch] - ii[y0 + patch, x0] + ii[y0, x0])


def _min_count(frac: float, patch: int) -> int:
    return int(np.ceil(frac * patch * patch - 1e-9))


def random_tile(
    rng: np.random.Generator,
    valid_lr: np.ndarray,
    patch: int,
    min_valid_frac: float,
    wet_lr: np.ndarray | None = None,
    min_wet_frac: float = 0.0,
    max_tries: int = 50,
) -> tuple[int, int] | None:
    ny, nx = valid_lr.shape
    if patch > min(ny, nx):
        raise ValueError(f"patch {patch} larger than mask {valid_lr.shape}")
    need_valid = max(1, _min_count(min_valid_frac, patch))
    need_wet = _min_count(min_wet_frac, patch)
    valid_ii = _integral(valid_lr)
    wet_ii = _integral(wet_lr) if wet_lr is not None and need_wet > 0 else None

    for _ in range(max_tries):
        y0 = int(rng.integers(0, ny - patch + 1))
        x0 = int(rng.integers(0, nx - patch + 1))
        if _count(valid_ii, y0, x0, patch) >= need_valid and (wet_ii is None or _count(wet_ii, y0, x0, patch) >= need_wet):
            return y0, x0

    ok = _window_sums(valid_ii, patch) >= need_valid
    if wet_ii is not None:
        ok &= _window_sums(wet_ii, patch) >= need_wet
    candidates = np.flatnonzero(ok)
    if candidates.size == 0:
        return None
    y0, x0 = divmod(int(candidates[rng.integers(candidates.size)]), ok.shape[1])
    return y0, x0
