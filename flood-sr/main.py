import argparse
from glob import glob
import logging
from pathlib import Path
import sys

from omegaconf import OmegaConf

from floodsr.config import CONFIG_DIR, GROUPS, load_config
from floodsr.data.prepare import prepare
from floodsr.engine.checkpoint import load_checkpoint
from floodsr.engine.evaluator import evaluate
from floodsr.engine.inference import infer
from floodsr.engine.trainer import train
from floodsr.errors import CompatibilityError, DataPrepError, UnknownNameError, UsageError

COMMANDS = ("prepare", "train", "validate", "infer")
_REQUIRED = {
    "prepare": ("data",),
    "train": ("model", "data"),
    "validate": ("ckpt",),
    "infer": ("ckpt", "input", "output"),
}
_USER_ERRORS = (CompatibilityError, DataPrepError, UsageError, UnknownNameError, FileNotFoundError)


def _check_required(command: str, cfg) -> None:
    missing = [k for k in _REQUIRED[command] if cfg.get(k) is None]
    if missing:
        keys = ", ".join(f"{k}=..." for k in missing)
        raise UsageError(f"{command} requires {keys}")


def _check_paths(command: str, cfg) -> None:
    if command in ("validate", "infer"):
        ckpt = Path(cfg.ckpt).expanduser()
        if not ckpt.is_file():
            raise FileNotFoundError(f"checkpoint not found: {cfg.ckpt}")
    if command == "infer":
        src = Path(cfg.input).expanduser()
        if not src.exists() and not glob(str(src)):
            raise FileNotFoundError(f"input not found: {cfg.input}")


def _restore_from_ckpt(cfg, overrides: list[str], config_dir: Path):
    if any(o.partition("=")[0] == "data" for o in overrides):
        return cfg
    ckpt_cfg = load_checkpoint(Path(cfg.ckpt).expanduser()).get("cfg") or {}
    restored = {}
    if "data" in ckpt_cfg:
        restored["data"] = ckpt_cfg["data"]
    if isinstance(ckpt_cfg.get("paths"), dict) and "prepared_dir" in ckpt_cfg["paths"]:
        restored["paths"] = {"prepared_dir": ckpt_cfg["paths"]["prepared_dir"]}
    if not restored:
        return cfg
    group_args = [o for o in overrides if o.partition("=")[0] in GROUPS]
    dotlist = [o for o in overrides if o.partition("=")[0] not in GROUPS]
    merged = OmegaConf.merge(load_config(group_args, config_dir=config_dir), restored)
    return OmegaConf.merge(merged, OmegaConf.from_dotlist(dotlist)) if dotlist else merged


def _error_line(msg: object) -> str:
    return " ".join(str(msg).splitlines())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="main.py")
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("overrides", nargs="*")
    ns = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    try:
        cfg = load_config(ns.overrides, config_dir=ns.config_dir)
        _check_required(ns.command, cfg)
        _check_paths(ns.command, cfg)
        if ns.command in ("validate", "infer"):
            cfg = _restore_from_ckpt(cfg, ns.overrides, ns.config_dir)
        if ns.command == "prepare":
            print(prepare(cfg))
        elif ns.command == "train":
            print(train(cfg))
        elif ns.command == "validate":
            print(evaluate(cfg)["out_dir"])
        elif ns.command == "infer":
            print(infer(cfg))
    except _USER_ERRORS as err:
        print(f"error: {_error_line(err)}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
