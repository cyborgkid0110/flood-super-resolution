from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, get_worker_info

from floodsr.data.manifest import Manifest
from floodsr.data.sampling import fixed_tiles, random_tile
from floodsr.data.transforms import Normalizer
from floodsr.errors import DataPrepError
from floodsr.io.gridnc import GridNcReader
from floodsr.io.png import read_png, rgb_to_depth
from floodsr.registry import get_dataset_cls, register_dataset

_MAX_DRAWS = 50


class SRDataset(Dataset):
    def __init__(self, manifest: Manifest, split: str, train: bool, length: int | None) -> None:
        if split not in manifest.splits:
            raise KeyError(f"unknown split '{split}', known: {sorted(manifest.splits)}")
        self.channels = manifest.channels
        self.scale = manifest.scale
        self.variables = list(manifest.variables)
        self.normalizer = Normalizer.from_dict(manifest.normalizer)
        self.source = manifest.source
        self.entries = manifest.splits[split]
        self.train = train
        self._length = length
        self._tiles: list[Any] = []
        self._rng: np.random.Generator | None = None
        self._rng_key: int | None = None
        self._seed = 0

    def _train_len(self) -> int:
        raise NotImplementedError

    def _train_item(self, rng: np.random.Generator) -> dict:
        raise NotImplementedError

    def _eval_item(self, tile: Any) -> dict:
        raise NotImplementedError

    def __len__(self) -> int:
        if self.train:
            return self._length if self._length is not None else self._train_len()
        return len(self._tiles)

    def __getitem__(self, index: int) -> dict:
        if self.train:
            return self._train_item(self._random())
        return self._eval_item(self._tiles[index])

    def _random(self) -> np.random.Generator:
        info = get_worker_info()
        key = None if info is None else info.seed
        if self._rng is None or key != self._rng_key:
            self._rng = np.random.default_rng(self._seed if key is None else key)
            self._rng_key = key
        return self._rng

    def _pack(self, lr: np.ndarray, hr: np.ndarray, mask: np.ndarray, meta: dict) -> dict:
        norm = self.normalizer.normalize
        return {
            "lr": torch.from_numpy(np.ascontiguousarray(norm(lr), dtype=np.float32)),
            "hr": torch.from_numpy(np.ascontiguousarray(norm(hr), dtype=np.float32)),
            "mask": torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32)),
            "meta": meta,
        }


def _has_valid(arr: np.ndarray) -> bool:
    return bool((~np.isnan(arr).any(0)).any())


def _patch_and_sampling(data_cfg) -> tuple[int | None, Any]:
    return data_cfg.get("patch_lr"), data_cfg.get("sampling") or {}


@register_dataset("png")
class PngPairDataset(SRDataset):
    def __init__(self, manifest: Manifest, split: str, data_cfg, train: bool, length: int | None) -> None:
        super().__init__(manifest, split, train, length)
        self.patch_lr, _ = _patch_and_sampling(data_cfg)
        self.colormap = manifest.meta.get("colormap")
        if not train:
            self._tiles = [(i, tile) for i in range(len(self.entries)) for tile in self._entry_tiles(i)]

    def _lr_hw(self, i: int) -> tuple[int, int]:
        with Image.open(self.entries[i]["lr"]) as img:
            w, h = img.size
        return h, w

    def _entry_tiles(self, i: int) -> list[tuple[int, int] | None]:
        return [None] if self.patch_lr is None else fixed_tiles(*self._lr_hw(i), self.patch_lr)

    def _train_len(self) -> int:
        return len(self.entries)

    def _read(self, path: str) -> np.ndarray:
        rgb = read_png(path)
        if self.colormap is None:
            return rgb.astype(np.float32)
        return rgb_to_depth(rgb, self.colormap["name"], self.colormap["vmin"], self.colormap["vmax"])

    def _train_item(self, rng: np.random.Generator) -> dict:
        i = int(rng.integers(len(self.entries)))
        tile = None
        if self.patch_lr is not None:
            h, w = self._lr_hw(i)
            if self.patch_lr > min(h, w):
                raise DataPrepError(f"patch_lr={self.patch_lr} larger than LR image {(h, w)} of {self.entries[i]['name']}")
            tile = (int(rng.integers(h - self.patch_lr + 1)), int(rng.integers(w - self.patch_lr + 1)))
        return self._item(i, tile)

    def _eval_item(self, tile: tuple[int, tuple[int, int] | None]) -> dict:
        return self._item(*tile)

    def _item(self, i: int, tile: tuple[int, int] | None) -> dict:
        entry = self.entries[i]
        lr, hr = self._read(entry["lr"]), self._read(entry["hr"])
        y0 = x0 = 0
        if tile is not None:
            (y0, x0), p, s = tile, self.patch_lr, self.scale
            lr = lr[:, y0 : y0 + p, x0 : x0 + p]
            hr = hr[:, y0 * s : (y0 + p) * s, x0 * s : (x0 + p) * s]
        mask = np.ones((1, *hr.shape[1:]), dtype=np.float32)
        meta = {"event": entry["name"], "t_index": 0, "y0": y0, "x0": x0, "scale": self.scale, "source": entry["hr"]}
        return self._pack(lr, hr, mask, meta)


@register_dataset("grid")
class GridPairDataset(SRDataset):
    def __init__(self, manifest: Manifest, split: str, data_cfg, train: bool, length: int | None) -> None:
        super().__init__(manifest, split, train, length)
        self.patch_lr, sampling = _patch_and_sampling(data_cfg)
        self.min_valid_frac = float(sampling.get("min_valid_frac", 0.5))
        self.min_wet_frac = float(sampling.get("min_wet_frac", 0.0))
        self.wet_threshold = float(sampling.get("wet_threshold", 0.01))
        self._wet_channel = self.variables.index("depth") if "depth" in self.variables else 0
        self._readers = {path: GridNcReader(path) for e in self.entries for path in (e["hr"], e["lr"])}
        for e in self.entries:
            self._check_entry(e)
        self._pairs = [(i, int(t)) for i, e in enumerate(self.entries) for t in e["t_indices"]]
        if not train:
            self._tiles = self._eval_tiles()

    def _check_entry(self, e: dict) -> None:
        hr, lr = self._readers[e["hr"]], self._readers[e["lr"]]
        if lr.spec.refine(self.scale) != hr.spec:
            raise DataPrepError(f"event '{e['event']}': HR grid is not LR grid refined by scale {self.scale}")
        missing = [v for v in self.variables if v not in hr.variables or v not in lr.variables]
        if missing:
            raise DataPrepError(f"event '{e['event']}': variables {missing} missing from grid files")
        self._check_times(e, hr.times, lr.times)

    @staticmethod
    def _check_times(e: dict, hr_times: np.ndarray, lr_times: np.ndarray) -> None:
        if len(hr_times) != len(lr_times):
            raise DataPrepError(f"event '{e['event']}': HR has {len(hr_times)} timesteps, LR has {len(lr_times)}")
        bad = np.flatnonzero(hr_times != lr_times)
        if bad.size:
            k = int(bad[0])
            raise DataPrepError(f"event '{e['event']}': HR/LR times differ at index {k}: {hr_times[k]} vs {lr_times[k]}")

    def _train_len(self) -> int:
        return len(self._pairs)

    def _read(self, path: str, t: int, ys: slice, xs: slice) -> np.ndarray:
        reader = self._readers[path]
        try:
            return reader.read(t, ys, xs, self.variables)
        finally:
            # HDF5 is not fork-safe: the main process must never keep a handle open
            if get_worker_info() is None:
                reader.close()

    def _read_lr(self, e: dict, t: int, ys: slice = slice(None), xs: slice = slice(None)) -> np.ndarray:
        return self._read(e["lr"], t, ys, xs)

    def _read_hr(self, e: dict, t: int, y0: int, x0: int, h: int, w: int) -> np.ndarray:
        s = self.scale
        return self._read(e["hr"], t, slice(y0 * s, (y0 + h) * s), slice(x0 * s, (x0 + w) * s))

    def _tile_extent(self, ny: int, nx: int) -> tuple[int, int]:
        return (ny, nx) if self.patch_lr is None else (self.patch_lr, self.patch_lr)

    def _eval_tiles(self) -> list[tuple[int, int, int, int]]:
        tiles = []
        for i, t in self._pairs:
            e = self.entries[i]
            valid = ~np.isnan(self._read_lr(e, t)).any(0)
            py, px = self._tile_extent(*valid.shape)
            for y0, x0 in [(0, 0)] if self.patch_lr is None else fixed_tiles(*valid.shape, self.patch_lr):
                if valid[y0 : y0 + py, x0 : x0 + px].any() and _has_valid(self._read_hr(e, t, y0, x0, py, px)):
                    tiles.append((i, t, y0, x0))
        return tiles

    def _draw_tile(self, rng: np.random.Generator) -> tuple[int, int, int, int, np.ndarray, np.ndarray]:
        for _ in range(_MAX_DRAWS):
            i, t = self._pairs[int(rng.integers(len(self._pairs)))]
            e = self.entries[i]
            lr = self._read_lr(e, t)
            valid = ~np.isnan(lr).any(0)
            if self.patch_lr is None:
                tile = (0, 0) if valid.any() else None
            else:
                wet = np.nan_to_num(lr[self._wet_channel]) > self.wet_threshold
                tile = random_tile(rng, valid, self.patch_lr, self.min_valid_frac, wet, self.min_wet_frac)
            if tile is None:
                continue
            y0, x0 = tile
            py, px = self._tile_extent(*valid.shape)
            hr = self._read_hr(e, t, y0, x0, py, px)
            if _has_valid(hr):
                return i, t, y0, x0, lr[:, y0 : y0 + py, x0 : x0 + px], hr
        raise DataPrepError(
            f"no valid training tile found in {_MAX_DRAWS} random draws "
            f"(min_valid_frac={self.min_valid_frac}, min_wet_frac={self.min_wet_frac}); "
            "lower data.sampling.min_wet_frac / data.sampling.min_valid_frac"
        )

    def _train_item(self, rng: np.random.Generator) -> dict:
        i, t, y0, x0, lr, hr = self._draw_tile(rng)
        return self._build(i, t, y0, x0, lr, hr)

    def _eval_item(self, tile: tuple[int, int, int, int]) -> dict:
        i, t, y0, x0 = tile
        p = self.patch_lr
        ys, xs = (slice(None), slice(None)) if p is None else (slice(y0, y0 + p), slice(x0, x0 + p))
        lr = self._read_lr(self.entries[i], t, ys, xs)
        return self._build(i, t, y0, x0, lr, self._read_hr(self.entries[i], t, y0, x0, *lr.shape[1:]))

    def _build(self, i: int, t: int, y0: int, x0: int, lr: np.ndarray, hr: np.ndarray) -> dict:
        e = self.entries[i]
        mask = (~np.isnan(hr).any(0, keepdims=True)).astype(np.float32)
        meta = {"event": e["event"], "t_index": t, "y0": y0, "x0": x0, "scale": self.scale, "source": e["hr"]}
        return self._pack(np.nan_to_num(lr, nan=0.0), np.nan_to_num(hr, nan=0.0), mask, meta)


def build_dataset(manifest: Manifest, split: str, data_cfg, train: bool, length: int | None = None) -> SRDataset:
    return get_dataset_cls(manifest.source)(manifest, split, data_cfg, train, length)
