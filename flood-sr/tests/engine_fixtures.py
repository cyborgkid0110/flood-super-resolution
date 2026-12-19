from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from floodsr.config import CONFIG_DIR
from floodsr.data.manifest import Manifest
from floodsr.io.gridnc import GridNcWriter, GridSpec
from floodsr.io.png import write_png

SCALE = 2
DEPTH_SCALE = 2.0
DX_HR = 1.0
TINY_RCAN = {"name": "rcan", "scale": "auto", "in_channels": "auto", "out_channels": "auto",
             "filters": 4, "n_groups": 1, "n_rcab": 1, "reduction": 2}
TINY_EDSR = {"name": "edsr", "scale": "auto", "in_channels": "auto", "out_channels": "auto",
             "filters": 4, "n_resblocks": 1, "res_scale": 1.0}


def make_cfg(tmp_path: Path, data_name: str, model: dict, patch_lr=None, epochs=2, steps=2, **train):
    base = OmegaConf.load(CONFIG_DIR / "base.yaml")
    extra = {
        "paths": {"prepared_dir": str(tmp_path / "prep"), "runs_dir": str(tmp_path / "runs")},
        "system": {"device": "cpu", "num_workers": 0, "amp_dtype": "auto", "seed": 0},
        "train": {"batch_size": 2, "epochs": epochs, "steps_per_epoch": steps,
                  "lr_schedule": {"milestones": [3], "lrs": [1e-3, 5e-4]}, **train},
        "eval": {"save_figures": 2},
        "infer": {"tile_lr": 8, "overlap": 2},
        "model": model,
        "data": {"name": data_name, "patch_lr": patch_lr, "sampling": {"min_valid_frac": 0.5, "wet_threshold": 0.01}},
    }
    return OmegaConf.merge(base, extra)


def save_manifest(cfg, manifest: Manifest) -> Path:
    path = Path(cfg.paths.prepared_dir) / cfg.data.name / "manifest.yaml"
    manifest.save(path)
    return path


def make_png_manifest(tmp_path: Path, n=4, lr=8) -> Manifest:
    rng = np.random.default_rng(0)
    entries = []
    for i in range(n):
        hr_path, lr_path = tmp_path / f"hr{i}.png", tmp_path / f"lr{i}.png"
        write_png(hr_path, rng.integers(0, 256, (3, lr * SCALE, lr * SCALE), dtype=np.uint8))
        write_png(lr_path, rng.integers(0, 256, (3, lr, lr), dtype=np.uint8))
        entries.append({"name": f"{i}", "hr": str(hr_path), "lr": str(lr_path)})
    return Manifest(
        source="png", scale=SCALE, channels=3, variables=["r", "g", "b"],
        normalizer={"kind": "png", "scale": 255.0},
        splits={"train": entries, "val": entries[:2]}, meta={},
    )


def write_grid(path: Path, spec: GridSpec, times, data: np.ndarray, attrs=None) -> None:
    with GridNcWriter(path, spec, ["depth"], times, attrs or {}) as w:
        for t in range(len(times)):
            w.write(t, {"depth": data[t]})


def make_grid_manifest(tmp_path: Path, ny_lr=12, nx_lr=10, nt=3, events=("a", "b")) -> Manifest:
    rng = np.random.default_rng(3)
    ny, nx = ny_lr * SCALE, nx_lr * SCALE
    outside = np.zeros((ny, nx), dtype=bool)
    outside[:4, :6] = True
    times = np.array([np.datetime64("2020-01-01T00:00:00") + np.timedelta64(i, "h") for i in range(nt)])
    spec_hr = GridSpec(0.0, float(ny), DX_HR, nx, ny)
    entries = []
    for ev in events:
        hr = rng.uniform(0.0, 1.5, (nt, ny, nx)).astype(np.float32)
        hr[:, outside] = np.nan
        lr = hr.reshape(nt, ny_lr, SCALE, nx_lr, SCALE).mean(axis=(2, 4)).astype(np.float32)
        write_grid(tmp_path / ev / "hr.nc", spec_hr, times, hr)
        write_grid(tmp_path / ev / "lr.nc", spec_hr.coarsen(SCALE), times, lr)
        entries.append({"event": ev, "hr": str(tmp_path / ev / "hr.nc"), "lr": str(tmp_path / ev / "lr.nc"),
                        "t_indices": list(range(nt))})
    return Manifest(
        source="grid", scale=SCALE, channels=1, variables=["depth"],
        normalizer={"kind": "depth", "scale": DEPTH_SCALE},
        splits={"train": entries, "val": entries[:1]}, meta={"dx_hr": DX_HR},
    )
