from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
from typing import Any

from omegaconf import DictConfig, OmegaConf

import floodsr.models  # noqa: F401
from floodsr.errors import CompatibilityError, ScaleMismatchError
from floodsr.registry import _REGISTRIES, get_model_cls

_RESERVED = {"name", "scale", "in_channels", "out_channels"}
_MAX_LISTED = 10


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hparams: dict[str, Any]
    scale: int
    in_channels: int
    out_channels: int


def _format_list(items: list[str]) -> str:
    shown = ", ".join(items[:_MAX_LISTED])
    extra = len(items) - _MAX_LISTED
    return f"{shown} (+{extra} more)" if extra > 0 else shown


def scale_from_shapes(pairs: Iterable[tuple[str, tuple[int, int], tuple[int, int]]]) -> int:
    bad: list[str] = []
    valid: list[tuple[str, int]] = []
    for name, (h_hr, w_hr), (h_lr, w_lr) in pairs:
        if h_hr <= 0 or w_hr <= 0 or h_lr <= 0 or w_lr <= 0:
            bad.append(f"{name} (non-positive shape {(h_hr, w_hr)}/{(h_lr, w_lr)})")
        elif h_hr % h_lr != 0 or w_hr % w_lr != 0:
            bad.append(f"{name} (non-integer ratio {h_hr}/{h_lr}, {w_hr}/{w_lr})")
        elif h_hr // h_lr != w_hr // w_lr:
            bad.append(f"{name} (anisotropic {h_hr // h_lr}x{w_hr // w_lr})")
        elif h_hr // h_lr < 2:
            bad.append(f"{name} (scale {h_hr // h_lr} < 2)")
        else:
            valid.append((name, h_hr // h_lr))

    if bad:
        raise ScaleMismatchError(f"invalid HR/LR scale in {len(bad)} pair(s): {_format_list(bad)}")
    if not valid:
        raise ScaleMismatchError("no HR/LR pairs provided to infer scale")

    counts = Counter(s for _, s in valid)
    if len(counts) == 1:
        return valid[0][1]

    top = counts.most_common(2)
    if top[0][1] > top[1][1]:
        offending = [f"{name} (scale={s})" for name, s in valid if s != top[0][0]]
    else:
        offending = [f"{name} (scale={s})" for name, s in valid]
    raise ScaleMismatchError(f"inconsistent HR/LR scales {sorted(counts)}: {_format_list(offending)}")


def scale_from_dx(dx_hr: float, dx_lr: float, rtol: float = 1e-6) -> int:
    if not (math.isfinite(dx_hr) and math.isfinite(dx_lr) and dx_hr > 0 and dx_lr > 0):
        raise ScaleMismatchError(f"dx_hr={dx_hr} and dx_lr={dx_lr} must be positive finite numbers")
    ratio = dx_lr / dx_hr
    scale = round(ratio)
    if scale < 2 or not math.isclose(ratio, scale, rel_tol=rtol, abs_tol=0.0):
        raise ScaleMismatchError(f"dx_lr/dx_hr = {dx_lr}/{dx_hr} ({ratio:.6g}) is not an integer >= 2 (rtol={rtol})")
    return int(scale)


def _resolve_channels(raw: Any, data_channels: int, field: str) -> int:
    if raw == "auto" or raw is None:
        return data_channels
    if isinstance(raw, bool) or not isinstance(raw, int) or raw != data_channels:
        raise CompatibilityError(f"model.{field}={raw} does not match data channels={data_channels}")
    return raw


def resolve_model_spec(
    model_cfg: Mapping[str, Any],
    *,
    data_scale: int,
    data_channels: int,
    patch_lr: int | None,
) -> ModelSpec:
    cfg = OmegaConf.to_container(model_cfg, resolve=True) if isinstance(model_cfg, DictConfig) else dict(model_cfg)
    name = cfg["name"]
    cls = get_model_cls(name)
    hparams = {k: v for k, v in cfg.items() if k not in _RESERVED}

    raw_scale = cfg.get("scale", "auto")
    if raw_scale == "auto" or raw_scale is None:
        scale = data_scale
    elif isinstance(raw_scale, bool) or not isinstance(raw_scale, int) or raw_scale != data_scale:
        raise ScaleMismatchError(f"model.scale={raw_scale} does not match data scale={data_scale}")
    else:
        scale = raw_scale

    ok, reason = cls.supported_scale(scale, **hparams)
    if not ok:
        alts = [
            m_name
            for m_name, m_cls in sorted(_REGISTRIES["model"].items())
            if m_name != name and hasattr(m_cls, "supported_scale") and m_cls.supported_scale(scale)[0]
        ]
        hint = f"; models supporting scale {scale}: {', '.join(alts)}" if alts else ""
        raise CompatibilityError(f"{reason}{hint}")

    in_channels = _resolve_channels(cfg.get("in_channels", "auto"), data_channels, "in_channels")
    out_channels = _resolve_channels(cfg.get("out_channels", "auto"), data_channels, "out_channels")

    mult = cls.input_multiple(**hparams)
    if patch_lr is not None:
        if isinstance(patch_lr, bool) or not isinstance(patch_lr, int):
            raise CompatibilityError(f"patch_lr={patch_lr!r} must be an integer")
        if patch_lr <= 0 or patch_lr % mult != 0:
            raise CompatibilityError(f"patch_lr={patch_lr} must be a positive multiple of {mult} for model '{name}'")

    return ModelSpec(
        name=name,
        hparams=hparams,
        scale=scale,
        in_channels=in_channels,
        out_channels=out_channels,
    )


def check_ckpt_compat(
    ckpt_meta: Mapping[str, Any],
    *,
    data_scale: int,
    data_channels: int,
    variables: list[str],
    normalizer: Mapping[str, Any] | None = None,
) -> None:
    spec = ckpt_meta.get("model_spec", ckpt_meta)
    ckpt_scale = spec["scale"]
    if ckpt_scale != data_scale:
        raise ScaleMismatchError(f"checkpoint scale={ckpt_scale} does not match data scale={data_scale}")

    ckpt_in = spec.get("in_channels", spec.get("channels"))
    if ckpt_in != data_channels:
        raise CompatibilityError(f"checkpoint in_channels={ckpt_in} does not match data channels={data_channels}")

    ckpt_out = spec.get("out_channels", spec.get("channels"))
    if ckpt_out != data_channels:
        raise CompatibilityError(f"checkpoint out_channels={ckpt_out} does not match data channels={data_channels}")

    ckpt_vars = list(ckpt_meta["variables"])
    data_vars = list(variables)
    if ckpt_vars != data_vars:
        raise CompatibilityError(f"checkpoint variables={ckpt_vars} do not match data variables={data_vars}")

    if normalizer is not None:
        ckpt_norm = ckpt_meta.get("normalizer")
        if ckpt_norm is None:
            raise CompatibilityError(f"checkpoint missing normalizer, expected {dict(normalizer)}")
        ckpt_kind, data_kind = ckpt_norm.get("kind"), normalizer.get("kind")
        if ckpt_kind != data_kind:
            raise CompatibilityError(
                f"checkpoint normalizer kind={ckpt_kind!r} does not match data normalizer kind={data_kind!r}"
            )
        ckpt_s, data_s = float(ckpt_norm["scale"]), float(normalizer["scale"])
        if not (math.isfinite(ckpt_s) and math.isfinite(data_s) and math.isclose(ckpt_s, data_s, rel_tol=1e-6, abs_tol=0.0)):
            raise CompatibilityError(
                f"checkpoint normalizer scale={ckpt_s} does not match data normalizer scale={data_s}"
            )
