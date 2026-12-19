import pytest
import torch

from floodsr.engine.amp import amp_dtype, autocast_ctx
from floodsr.errors import UsageError

CUDA = torch.device("cuda")
CPU = torch.device("cpu")


@pytest.fixture
def capability(monkeypatch):
    def set_capability(major: int, minor: int = 0) -> None:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: (major, minor))

    return set_capability


@pytest.mark.parametrize("cap, expected", [((7, 0), torch.float16), ((7, 5), torch.float16), ((8, 0), torch.bfloat16), ((9, 0), torch.bfloat16)])
def test_auto_picks_by_compute_capability(capability, cap, expected):
    capability(*cap)
    assert amp_dtype(CUDA, "auto") is expected


def test_auto_ignores_emulated_bf16_support_flag(capability, monkeypatch):
    capability(7, 0)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *_a, **_k: True)
    assert amp_dtype(CUDA, "auto") is torch.float16


@pytest.mark.parametrize("setting", ["auto", "bf16", "fp16", "off"])
def test_cpu_never_autocasts(setting):
    assert amp_dtype(CPU, setting) is None


@pytest.mark.parametrize("cap", [(7, 0), (8, 0)])
def test_off_disables_on_cuda(capability, cap):
    capability(*cap)
    assert amp_dtype(CUDA, "off") is None


def test_explicit_fp16_on_any_gpu(capability):
    capability(8, 0)
    assert amp_dtype(CUDA, "fp16") is torch.float16


def test_explicit_bf16_needs_capability_8(capability):
    capability(8, 6)
    assert amp_dtype(CUDA, "bf16") is torch.bfloat16
    capability(7, 0)
    with pytest.raises(UsageError, match="bf16"):
        amp_dtype(CUDA, "bf16")


@pytest.mark.parametrize("device", [CPU, CUDA])
@pytest.mark.parametrize("setting", ["bf16x", "true", True, None])
def test_unknown_setting_rejected(capability, device, setting):
    capability(8, 0)
    with pytest.raises(UsageError, match="amp_dtype"):
        amp_dtype(device, setting)


def test_autocast_ctx_none_is_a_noop():
    with autocast_ctx(CPU, None):
        assert not torch.is_autocast_enabled("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_autocast_ctx_enables_cuda_autocast():
    with autocast_ctx(CUDA, torch.float16):
        assert torch.is_autocast_enabled("cuda")
        assert torch.get_autocast_dtype("cuda") is torch.float16
