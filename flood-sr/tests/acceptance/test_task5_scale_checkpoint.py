import pytest
import torch

from floodsr.config import load_config
from floodsr.data.scale import check_ckpt_compat, resolve_model_spec, scale_from_dx, scale_from_shapes
from floodsr.engine.checkpoint import load_checkpoint, model_from_checkpoint, save_checkpoint
from floodsr.errors import CompatibilityError, ScaleMismatchError
from floodsr.models import build_model


def test_odd_rectangular_pairs_infer_scale_from_a_generator():
    pairs = [("upstream", (222, 318), (37, 53)), ("downstream", (102, 138), (17, 23))]

    assert scale_from_shapes(iter(pairs)) == 6


@pytest.mark.parametrize(
    ("hr", "lr", "details"),
    [((220, 318), (37, 53), ("220", "37")), ((222, 265), (37, 53), ("6", "5"))],
)
def test_wrong_shape_reports_pair_and_ratio(hr, lr, details):
    with pytest.raises(ScaleMismatchError) as error:
        scale_from_shapes([("estuary.png", hr, lr)])

    message = str(error.value)
    assert "estuary.png" in message
    assert all(value in message for value in details)


def test_inconsistent_scale_caps_outlier_names():
    matching = [(f"main-{i:02d}.png", (148, 212), (37, 53)) for i in range(13)]
    outliers = [(f"outlier-{i:02d}.png", (222, 318), (37, 53)) for i in range(12)]
    with pytest.raises(ScaleMismatchError) as error:
        scale_from_shapes(iter(matching + outliers))

    message = str(error.value)
    assert all(name in message for name, _, _ in outliers[:10])
    assert all(name not in message for name, _, _ in outliers[10:] + matching)
    assert "4" in message and "6" in message


def test_spacing_ratio_uses_relative_tolerance():
    assert scale_from_dx(0.21, 1.26000063) == 6
    with pytest.raises(ScaleMismatchError, match=r"1\.26000252.*0\.21"):
        scale_from_dx(0.21, 1.26000252)


def test_auto_and_matching_explicit_model_configs_resolve_to_same_spec():
    cfg = load_config(["model=resunet", "model.filters=${train.batch_size}", "model.depth=3"])
    auto_spec = resolve_model_spec(cfg.model, data_scale=5, data_channels=3, patch_lr=24)
    assert (auto_spec.scale, auto_spec.in_channels, auto_spec.out_channels) == (5, 3, 3)
    assert auto_spec.hparams["filters"] == cfg.train.batch_size

    cfg.model.scale = 5
    cfg.model.in_channels = 3
    cfg.model.out_channels = 3
    assert resolve_model_spec(cfg.model, data_scale=5, data_channels=3, patch_lr=None) == auto_spec


@pytest.mark.parametrize(
    ("name", "overrides", "scale", "channels", "patch", "details"),
    [
        ("resunet", ["model.scale=3"], 6, 1, 48, ("model.scale=3", "data scale=6")),
        ("rcan", [], 7, 1, 48, ("RCAN", "7", "resunet")),
        ("edsr", ["model.in_channels=3"], 6, 1, 48, ("in_channels=3", "channels=1")),
        ("edsr", ["model.out_channels=1"], 6, 3, 48, ("out_channels=1", "channels=3")),
        ("resunet", [], 6, 1, 40, ("patch_lr=40", "16", "resunet")),
        ("resunet", [], 6, 1, 32.0, ("patch_lr=32.0", "integer")),
    ],
)
def test_model_compatibility_reports_conflicting_values(name, overrides, scale, channels, patch, details):
    cfg = load_config([f"model={name}", f"data.patch_lr={patch}", *overrides])
    with pytest.raises(CompatibilityError) as error:
        resolve_model_spec(cfg.model, data_scale=scale, data_channels=channels, patch_lr=cfg.data.patch_lr)

    assert all(value in str(error.value) for value in details)


@pytest.mark.parametrize("save_device", ["cpu", "cuda"])
def test_checkpoint_roundtrip_preserves_cpu_output_and_metadata(tmp_path, save_device):
    if save_device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    cfg = load_config(
        ["model=rcan", "model.filters=8", "model.n_groups=1", "model.n_rcab=1", "model.reduction=4"]
    )
    spec = resolve_model_spec(cfg.model, data_scale=6, data_channels=1, patch_lr=None)
    model = build_model(cfg.model, 1, 1, spec.scale).eval()
    image = torch.linspace(0, 1, 35).reshape(1, 1, 5, 7)
    with torch.inference_mode():
        expected = model(image)
    model.to(save_device)

    normalizer = {"kind": "depth", "scale": 2.75}
    path = tmp_path / "checkpoints" / "best.pt"
    save_checkpoint(path, model=model, model_spec=spec, normalizer=normalizer, variables=["depth"], dx_hr=0.21, cfg=cfg)
    loaded = load_checkpoint(path)
    assert loaded["normalizer"] == normalizer
    assert loaded["variables"] == ["depth"]
    assert loaded["dx_hr"] == 0.21
    assert loaded["cfg"]["model"]["n_rcab"] == 1
    assert {tensor.device.type for tensor in loaded["model"].values()} == {"cpu"}
    check_ckpt_compat(loaded, data_scale=6, data_channels=1, variables=["depth"])

    restored, restored_spec = model_from_checkpoint(loaded)
    assert restored_spec == spec
    with torch.inference_mode():
        assert torch.equal(restored.eval()(image), expected)


def checkpoint_meta():
    return {
        "model_spec": {"name": "edsr", "scale": 6, "in_channels": 2, "out_channels": 2},
        "variables": ["depth", "velocity"],
        "normalizer": {"kind": "depth", "scale": 2.75},
        "dx_hr": 0.21,
    }


@pytest.mark.parametrize(
    ("changes", "details"),
    [
        ({"data_scale": 3}, ("scale=6", "scale=3")),
        ({"data_channels": 1}, ("channels=2", "channels=1")),
        ({"variables": ["velocity", "depth"]}, ("['depth', 'velocity']", "['velocity', 'depth']")),
    ],
)
def test_checkpoint_mismatch_identifies_both_sides(changes, details):
    data = {"data_scale": 6, "data_channels": 2, "variables": ["depth", "velocity"], **changes}

    with pytest.raises(CompatibilityError) as error:
        check_ckpt_compat(checkpoint_meta(), **data)

    assert all(value in str(error.value) for value in details)


def test_checkpoint_rejects_output_channel_mismatch():
    meta = checkpoint_meta()
    meta["model_spec"]["out_channels"] = 1

    with pytest.raises(CompatibilityError) as error:
        check_ckpt_compat(meta, data_scale=6, data_channels=2, variables=["depth", "velocity"])

    message = str(error.value)
    assert "out" in message and "1" in message and "2" in message


def test_checkpoint_rejects_different_data_normalizer():
    with pytest.raises(CompatibilityError) as error:
        check_ckpt_compat(
            checkpoint_meta(),
            data_scale=6,
            data_channels=2,
            variables=["depth", "velocity"],
            normalizer={"kind": "depth", "scale": 3.5},
        )

    message = str(error.value)
    assert "normalizer" in message and "2.75" in message and "3.5" in message
