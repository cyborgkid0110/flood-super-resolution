from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from floodsr.errors import UsageError

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
GROUPS = ("model", "data")


def load_config(args: list[str], config_dir: Path = CONFIG_DIR) -> DictConfig:
    config_dir = Path(config_dir)
    cfg = OmegaConf.load(config_dir / "base.yaml")
    selected: dict[str, str] = {}
    dotlist: list[str] = []
    for arg in args:
        key, sep, value = arg.partition("=")
        if not sep or not all(key.split(".")):
            raise UsageError(f"expected key=value with a non-empty dotted key, got '{arg}'")
        if key in GROUPS:
            selected[key] = value
        else:
            dotlist.append(arg)
    for group in GROUPS:
        if group not in selected:
            continue
        path = config_dir / group / f"{selected[group]}.yaml"
        if not path.exists():
            known = sorted(p.stem for p in (config_dir / group).glob("*.yaml"))
            raise FileNotFoundError(f"{group} config '{selected[group]}' not found in {path.parent}, known: {known}")
        cfg = OmegaConf.merge(cfg, {group: OmegaConf.load(path)})
    if dotlist:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(dotlist))
    return cfg
