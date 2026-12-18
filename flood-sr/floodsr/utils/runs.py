from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

MANIFEST_NAME = "manifest.yaml"


def manifest_path(cfg: Mapping) -> Path:
    return Path(cfg["paths"]["prepared_dir"]).expanduser() / cfg["data"]["name"] / MANIFEST_NAME


def make_run_dir(
    runs_dir: str | Path, model_name: str, data_name: str, scale: int, tag: str | None = None, cfg: Mapping | None = None
) -> Path:
    stem = f"{datetime.now():%Y%m%d-%H%M}_{model_name}_{data_name}_x{scale}" + (f"_{tag}" if tag else "")
    run = Path(runs_dir).expanduser() / stem
    suffix = 1
    while run.exists():
        suffix += 1
        run = run.with_name(f"{stem}-{suffix}")
    for sub in ("checkpoints", "figures", "tb"):
        (run / sub).mkdir(parents=True)
    if cfg is not None:
        OmegaConf.save(cfg if isinstance(cfg, DictConfig) else OmegaConf.create(dict(cfg)), run / "config.yaml")
    return run


def run_dir_of(ckpt_path: str | Path) -> Path:
    parent = Path(ckpt_path).expanduser().parent
    return parent.parent if parent.name == "checkpoints" else parent
