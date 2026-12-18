from collections.abc import Mapping
from dataclasses import asdict
import math
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf
import torch

from floodsr.data.scale import ModelSpec, check_ckpt_compat  # noqa: F401
from floodsr.models import build_model
from floodsr.models.base import SRModel


def _to_plain_dict(obj: Mapping[str, Any] | None) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, DictConfig):
        return OmegaConf.to_container(obj, resolve=True)
    return dict(obj)


def save_checkpoint(
    path: str | Path,
    *,
    model: SRModel,
    model_spec: ModelSpec,
    normalizer: dict[str, Any],
    variables: list[str],
    optimizer: Any = None,
    scheduler: Any = None,
    scaler: Any = None,
    epoch: int = 0,
    step: int = 0,
    best_val: float = math.inf,
    cfg: Mapping[str, Any] | None = None,
    dx_hr: float | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "model_spec": asdict(model_spec),
        "normalizer": _to_plain_dict(normalizer),
        "variables": list(variables),
        "dx_hr": None if dx_hr is None else float(dx_hr),
        "cfg": _to_plain_dict(cfg),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "step": int(step),
        "best_val": float(best_val),
        "extra": dict(extra or {}),
    }
    torch.save(payload, out)
    return out


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(Path(path), map_location=map_location, weights_only=False)


def model_from_checkpoint(ckpt: Mapping[str, Any]) -> tuple[SRModel, ModelSpec]:
    spec_d = ckpt["model_spec"]
    spec = ModelSpec(
        name=spec_d["name"],
        hparams=dict(spec_d["hparams"]),
        scale=int(spec_d["scale"]),
        in_channels=int(spec_d["in_channels"]),
        out_channels=int(spec_d["out_channels"]),
    )
    model = build_model({"name": spec.name, **spec.hparams}, spec.in_channels, spec.out_channels, spec.scale)
    model.load_state_dict(ckpt["model"])
    return model, spec
