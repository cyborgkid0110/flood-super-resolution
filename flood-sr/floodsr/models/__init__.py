from collections.abc import Mapping

from floodsr.models import edsr, rcan, resunet  # noqa: F401  (register models)
from floodsr.models.base import SRModel
from floodsr.registry import get_model_cls

_RESERVED = {"name", "scale", "in_channels", "out_channels"}


def build_model(model_cfg: Mapping, in_channels: int, out_channels: int, scale: int) -> SRModel:
    cls = get_model_cls(model_cfg["name"])
    hp = {k: v for k, v in model_cfg.items() if k not in _RESERVED}
    return cls(in_channels, out_channels, scale, **hp)
