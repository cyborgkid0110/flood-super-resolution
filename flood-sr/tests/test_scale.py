import pytest
from omegaconf import OmegaConf

from floodsr.data.scale import (
    ModelSpec,
    check_ckpt_compat,
    resolve_model_spec,
    scale_from_dx,
    scale_from_shapes,
)
from floodsr.errors import CompatibilityError, ScaleMismatchError


def test_scale_from_shapes_ok():
    assert scale_from_shapes([("a", (256, 256), (64, 64))] * 3) == 4
    assert scale_from_shapes([("b", (384, 384), (64, 64))]) == 6


def test_scale_non_integer():
    with pytest.raises(ScaleMismatchError, match="bad"):
        scale_from_shapes([("ok", (256, 256), (64, 64)), ("bad", (250, 250), (64, 64))])


def test_scale_anisotropic():
    with pytest.raises(ScaleMismatchError, match="aniso"):
        scale_from_shapes([("aniso", (256, 128), (64, 64))])


def test_scale_inconsistent():
    pairs = [
        ("p1", (256, 256), (64, 64)),
        ("p2", (256, 256), (64, 64)),
        ("odd_one", (128, 128), (64, 64)),
    ]
    with pytest.raises(ScaleMismatchError, match="odd_one"):
        scale_from_shapes(pairs)


def test_scale_from_shapes_limits_offending_names():
    pairs = [(f"bad_{i}", (100, 100), (30, 30)) for i in range(15)]
    with pytest.raises(ScaleMismatchError) as exc_info:
        scale_from_shapes(pairs)
    msg = str(exc_info.value)
    assert "bad_0" in msg
    assert "bad_9" in msg
    assert "bad_10" not in msg


def test_scale_from_shapes_empty():
    with pytest.raises(ScaleMismatchError):
        scale_from_shapes([])


def test_scale_from_dx():
    assert scale_from_dx(1.0, 8.0) == 8
    assert scale_from_dx(0.5, 3.0) == 6
    with pytest.raises(ScaleMismatchError):
        scale_from_dx(1.0, 4.5)
    with pytest.raises(ScaleMismatchError):
        scale_from_dx(1.0, 1.0)
    with pytest.raises(ScaleMismatchError):
        scale_from_dx(0.0, 4.0)


def test_resolve_auto():
    cfg = OmegaConf.create(
        {"name": "rcan", "scale": "auto", "in_channels": "auto", "out_channels": "auto", "filters": 16}
    )
    spec = resolve_model_spec(cfg, data_scale=6, data_channels=1, patch_lr=32)
    assert spec == ModelSpec(name="rcan", hparams={"filters": 16}, scale=6, in_channels=1, out_channels=1)


def test_resolve_explicit_mismatch():
    cfg = {"name": "edsr", "scale": 8, "in_channels": "auto", "out_channels": "auto", "filters": 8}
    with pytest.raises(CompatibilityError) as exc_info:
        resolve_model_spec(cfg, data_scale=4, data_channels=3, patch_lr=32)
    msg = str(exc_info.value)
    assert "8" in msg and "4" in msg


def test_resolve_unsupported_scale():
    cfg = {"name": "edsr", "scale": "auto", "in_channels": "auto", "out_channels": "auto", "filters": 8}
    with pytest.raises(CompatibilityError, match="resunet"):
        resolve_model_spec(cfg, data_scale=5, data_channels=3, patch_lr=32)


def test_resolve_channel_mismatch():
    cfg = {"name": "edsr", "scale": "auto", "in_channels": 3, "out_channels": "auto"}
    with pytest.raises(CompatibilityError, match="3"):
        resolve_model_spec(cfg, data_scale=4, data_channels=1, patch_lr=32)


def test_resolve_patch_multiple():
    cfg = {"name": "resunet", "scale": "auto", "in_channels": "auto", "out_channels": "auto", "depth": 4}
    with pytest.raises(CompatibilityError, match="16"):
        resolve_model_spec(cfg, data_scale=4, data_channels=1, patch_lr=40)
    spec = resolve_model_spec(cfg, data_scale=4, data_channels=1, patch_lr=None)
    assert spec.scale == 4


@pytest.mark.parametrize("bad_patch", [32.0, "32", True])
def test_resolve_patch_non_int_rejected(bad_patch):
    cfg = {"name": "edsr", "scale": "auto", "in_channels": "auto", "out_channels": "auto"}
    with pytest.raises(CompatibilityError, match="integer"):
        resolve_model_spec(cfg, data_scale=4, data_channels=1, patch_lr=bad_patch)


def test_ckpt_mismatch_scale():
    meta = {
        "model_spec": {"name": "edsr", "hparams": {}, "scale": 4, "in_channels": 1, "out_channels": 1},
        "variables": ["depth"],
    }
    with pytest.raises(CompatibilityError, match="4"):
        check_ckpt_compat(meta, data_scale=2, data_channels=1, variables=["depth"])


def test_ckpt_mismatch_channels():
    meta = {
        "model_spec": {"name": "edsr", "hparams": {}, "scale": 4, "in_channels": 3, "out_channels": 3},
        "variables": ["rgb"],
    }
    with pytest.raises(CompatibilityError, match="3"):
        check_ckpt_compat(meta, data_scale=4, data_channels=1, variables=["rgb"])


def test_ckpt_mismatch_out_channels():
    meta = {
        "model_spec": {"name": "edsr", "hparams": {}, "scale": 4, "in_channels": 1, "out_channels": 3},
        "variables": ["depth"],
    }
    with pytest.raises(CompatibilityError, match="out_channels"):
        check_ckpt_compat(meta, data_scale=4, data_channels=1, variables=["depth"])


def test_ckpt_mismatch_variables():
    meta = {
        "model_spec": {"name": "edsr", "hparams": {}, "scale": 4, "in_channels": 1, "out_channels": 1},
        "variables": ["depth"],
    }
    with pytest.raises(CompatibilityError, match="depth"):
        check_ckpt_compat(meta, data_scale=4, data_channels=1, variables=["velocity"])


def test_ckpt_normalizer_compat():
    meta = {
        "model_spec": {"name": "edsr", "hparams": {}, "scale": 4, "in_channels": 1, "out_channels": 1},
        "variables": ["depth"],
        "normalizer": {"kind": "depth", "scale": 2.0},
    }
    check_ckpt_compat(meta, data_scale=4, data_channels=1, variables=["depth"], normalizer={"kind": "depth", "scale": 2.0 + 1e-7})

    with pytest.raises(CompatibilityError) as exc_kind:
        check_ckpt_compat(meta, data_scale=4, data_channels=1, variables=["depth"], normalizer={"kind": "png", "scale": 2.0})
    assert "depth" in str(exc_kind.value) and "png" in str(exc_kind.value)

    with pytest.raises(CompatibilityError) as exc_scale:
        check_ckpt_compat(meta, data_scale=4, data_channels=1, variables=["depth"], normalizer={"kind": "depth", "scale": 2.5})
    assert "2.0" in str(exc_scale.value) and "2.5" in str(exc_scale.value)


def test_ckpt_compat_ok():
    meta = {
        "model_spec": {"name": "edsr", "hparams": {}, "scale": 4, "in_channels": 1, "out_channels": 1},
        "variables": ["depth"],
    }
    check_ckpt_compat(meta, data_scale=4, data_channels=1, variables=["depth"])
