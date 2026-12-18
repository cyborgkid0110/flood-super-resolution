import pytest
import torch

from floodsr.models import build_model
from floodsr.models.common import factorize_scale
from floodsr.models.edsr import EDSR
from floodsr.models.rcan import RCAN
from floodsr.models.resunet import ResUNet

TINY = {
    "resunet": dict(filters=8, depth=1),
    "edsr": dict(filters=8, n_resblocks=1),
    "rcan": dict(filters=8, n_groups=1, n_rcab=1, reduction=4),
}


def test_factorize_scale():
    assert factorize_scale(2) == [2]
    assert factorize_scale(4) == [2, 2]
    assert factorize_scale(6) == [2, 3]
    assert factorize_scale(8) == [2, 2, 2]
    assert factorize_scale(9) == [3, 3]
    assert factorize_scale(5) is None
    assert factorize_scale(7) is None


@pytest.mark.parametrize("scale", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("name", ["resunet", "edsr", "rcan"])
@pytest.mark.parametrize("channels", [3, 1])
def test_output_shape(name, scale, channels):
    cfg = {"name": name, **TINY[name]}
    model = build_model(cfg, channels, channels, scale)
    out = model(torch.randn(2, channels, 16, 16))
    assert out.shape == (2, channels, 16 * scale, 16 * scale)


def test_unsupported_scale():
    ok, msg = EDSR.supported_scale(5)
    assert ok is False and "5" in msg
    assert RCAN.supported_scale(5)[0] is False
    assert EDSR.supported_scale(6)[0] is True
    assert ResUNet.supported_scale(5)[0] is True


@pytest.mark.parametrize("cls", [ResUNet, EDSR, RCAN])
@pytest.mark.parametrize("scale", [0, 1, -2, 2.5, True])
def test_invalid_scale_rejected(cls, scale):
    ok, msg = cls.supported_scale(scale)
    assert ok is False and "integer >= 2" in msg
    with pytest.raises(ValueError, match="integer >= 2"):
        cls(3, 3, scale)


@pytest.mark.parametrize("scale", [0, 1, -2, -4])
def test_factorize_scale_below_two(scale):
    assert factorize_scale(scale) is None


def test_unsupported_scale_rejected_at_construction():
    with pytest.raises(ValueError, match="5"):
        EDSR(3, 3, 5, filters=8, n_resblocks=1)


def test_input_multiple():
    assert ResUNet.input_multiple(depth=4) == 16
    assert ResUNet.input_multiple(depth=2) == 4
    assert EDSR.input_multiple() == 1
    assert RCAN.input_multiple() == 1


def test_resunet_param_count():
    model = ResUNet(3, 3, 4, filters=128, depth=4, filter_growth=1)
    n = sum(p.numel() for p in model.parameters())
    assert 2.0e6 <= n <= 6.0e6


def test_resunet_filter_growth():
    flat = ResUNet(3, 3, 4, filters=8, depth=2, filter_growth=1)
    grown = ResUNet(3, 3, 4, filters=8, depth=2, filter_growth=2)
    count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert count(grown) > count(flat)


def test_build_model_from_cfg():
    cfg = {"name": "rcan", "filters": 8, "n_groups": 1, "n_rcab": 1, "reduction": 4, "scale": "auto"}
    assert isinstance(build_model(cfg, 1, 1, 4), RCAN)


def test_build_model_unknown_name():
    with pytest.raises(KeyError, match="nope"):
        build_model({"name": "nope"}, 1, 1, 4)
