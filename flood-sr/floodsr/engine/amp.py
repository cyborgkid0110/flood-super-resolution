import contextlib

import torch

from floodsr.errors import UsageError

AMP_SETTINGS = ("auto", "bf16", "fp16", "off")
BF16_MIN_CAPABILITY = (8, 0)  # earlier GPUs only emulate bf16, which is slow


def amp_dtype(device: torch.device, setting: str) -> torch.dtype | None:
    if setting is False:  # YAML reads a bare `off` as false
        setting = "off"
    if setting not in AMP_SETTINGS:
        raise UsageError(f"system.amp_dtype must be one of {list(AMP_SETTINGS)}, got {setting!r}")
    if device.type != "cuda" or setting == "off":
        return None
    native_bf16 = tuple(torch.cuda.get_device_capability(device)) >= BF16_MIN_CAPABILITY
    if setting == "bf16" and not native_bf16:
        raise UsageError("system.amp_dtype=bf16 needs a GPU with compute capability >= 8.0, use fp16 or auto")
    return torch.bfloat16 if setting == "bf16" or (setting == "auto" and native_bf16) else torch.float16


def autocast_ctx(device: torch.device, dtype: torch.dtype | None):
    return torch.autocast(device.type, dtype=dtype) if dtype is not None else contextlib.nullcontext()
