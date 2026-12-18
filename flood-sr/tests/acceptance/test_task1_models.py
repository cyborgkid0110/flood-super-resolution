import signal
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

from floodsr.config import load_config
from floodsr.models import build_model
from floodsr.registry import get_model_cls


SMALL_MODEL_OVERRIDES = {
    "resunet": ["model.depth=2"],
    "edsr": ["model.n_resblocks=1"],
    "rcan": ["model.n_groups=1", "model.n_rcab=1", "model.reduction=4"],
}


def small_config(name):
    args = [f"model={name}", "model.filters=8", *SMALL_MODEL_OVERRIDES[name]]
    return load_config(args).model


@pytest.mark.parametrize("name", SMALL_MODEL_OVERRIDES)
@pytest.mark.parametrize("scale", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("channels", [1, 3])
def test_model_yaml_builds_for_rectangular_inputs(name, scale, channels):
    config = small_config(name)
    model = build_model(config, channels, channels, scale).eval()
    height, width = (12, 20) if name == "resunet" else (7, 11)

    with torch.inference_mode():
        result = model(torch.ones(2, channels, height, width))

    assert result.shape == (2, channels, height * scale, width * scale)
    assert torch.isfinite(result).all()


@pytest.mark.parametrize("name", ["edsr", "rcan"])
@pytest.mark.parametrize("scale", [5, 7])
def test_unsupported_integer_scale_explains_pixelshuffle_factors(name, scale):
    model_cls = get_model_cls(name)
    ok, reason = model_cls.supported_scale(scale)
    assert not ok
    assert name.upper() in reason
    assert str(scale) in reason
    assert "2^a" in reason and "3^b" in reason

    with pytest.raises(ValueError, match=str(scale)):
        build_model(small_config(name), 1, 1, scale)


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="requires a POSIX timer")
@pytest.mark.parametrize("name", ["edsr", "rcan"])
def test_zero_scale_is_rejected_without_hanging(name):
    code = """
import signal
import sys
from floodsr.models import build_model
from floodsr.registry import get_model_cls

name = sys.argv[1]
signal.setitimer(signal.ITIMER_REAL, 1)
try:
    ok, reason = get_model_cls(name).supported_scale(0)
    assert not ok and "0" in reason
    try:
        build_model({"name": name}, 1, 1, 0)
    except ValueError as error:
        assert "0" in str(error)
    else:
        raise AssertionError(f"{name} did not reject scale 0")
finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
"""
    result = subprocess.run([sys.executable, "-c", code, name], capture_output=True, text=True, timeout=15)
    assert result.returncode != -signal.SIGALRM, "scale-zero validation did not terminate"
    assert result.returncode == 0, result.stderr


def test_resunet_rejects_fractional_scale():
    model_cls = get_model_cls("resunet")
    ok, reason = model_cls.supported_scale(2.5)

    assert not ok
    assert "2.5" in reason
    with pytest.raises(ValueError, match="2.5"):
        build_model(small_config("resunet"), 1, 1, 2.5)


def test_resunet_input_multiple_supports_padding_and_cropping_odd_sizes():
    cfg = load_config(["model=resunet", "model.filters=8"]).model
    multiple = get_model_cls("resunet").input_multiple(depth=cfg.depth)
    assert multiple == 16
    height, width, scale = 37, 53, 5
    image = torch.ones(1, 1, height, width)
    model = build_model(cfg, 1, 1, scale).eval()

    with torch.inference_mode():
        with pytest.raises((ValueError, RuntimeError)):
            model(image)
        padded = F.pad(image, (0, -width % multiple, 0, -height % multiple))
        output = model(padded)

    assert output.shape == (1, 1, padded.shape[-2] * scale, padded.shape[-1] * scale)
    assert output[..., : height * scale, : width * scale].shape == (1, 1, 185, 265)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("name", SMALL_MODEL_OVERRIDES)
def test_cuda_autocast_model_forward(name, dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("GPU does not support bf16")
    model = build_model(small_config(name), 1, 3, 6).cuda().eval()
    samples = torch.linspace(0, 1, 12 * 20, device="cuda").reshape(1, 1, 12, 20)

    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=dtype):
        result = model(samples)

    assert result.shape == (1, 3, 72, 120)
    assert result.dtype in (dtype, torch.float32)
    assert torch.isfinite(result).all()


def test_default_resunet_parameter_count_in_plan_range():
    config = load_config(["model=resunet"]).model
    assert (config.filters, config.depth, config.filter_growth) == (128, 4, 1)
    model = build_model(config, 3, 3, 4)
    count = sum(param.numel() for param in model.parameters())

    assert 2_000_000 <= count <= 6_000_000


def test_model_imports_do_not_load_io_or_data():
    code = """
import sys
from floodsr.models import build_model

for name in ("edsr", "rcan", "resunet"):
    build_model({"name": name, "filters": 8}, 1, 1, 2)

for package in ("floodsr.io", "floodsr.data"):
    assert not any(name == package or name.startswith(package + ".") for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=15)
