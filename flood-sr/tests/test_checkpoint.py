import torch
from omegaconf import OmegaConf

from floodsr.data.scale import ModelSpec, check_ckpt_compat
from floodsr.engine.checkpoint import load_checkpoint, model_from_checkpoint, save_checkpoint
from floodsr.models import build_model


def test_checkpoint_roundtrip(tmp_path):
    spec = ModelSpec(
        name="rcan",
        hparams={"filters": 8, "n_groups": 1, "n_rcab": 1, "reduction": 4},
        scale=4,
        in_channels=1,
        out_channels=1,
    )
    model = build_model({"name": spec.name, **spec.hparams}, spec.in_channels, spec.out_channels, spec.scale)
    model.eval()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    cfg = OmegaConf.create({"model": {"name": "rcan"}, "train": {"batch_size": 2}})

    ckpt_path = tmp_path / "checkpoints" / "best.pt"
    save_checkpoint(
        ckpt_path,
        model=model,
        model_spec=spec,
        normalizer={"kind": "depth", "scale": 2.5},
        variables=["depth"],
        optimizer=opt,
        scheduler=sched,
        epoch=5,
        step=50,
        best_val=0.123,
        cfg=cfg,
        dx_hr=1.0,
    )

    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    assert ckpt["epoch"] == 5
    assert ckpt["step"] == 50
    assert ckpt["best_val"] == 0.123
    assert ckpt["normalizer"] == {"kind": "depth", "scale": 2.5}
    assert ckpt["variables"] == ["depth"]
    assert ckpt["dx_hr"] == 1.0
    assert type(ckpt["cfg"]) is dict
    assert ckpt["cfg"]["train"]["batch_size"] == 2
    assert ckpt["optimizer"] is not None
    assert ckpt["scheduler"] is not None
    assert ckpt["scaler"] is None

    check_ckpt_compat(ckpt, data_scale=4, data_channels=1, variables=["depth"])

    loaded_model, loaded_spec = model_from_checkpoint(ckpt)
    loaded_model.eval()
    assert loaded_spec == spec

    x = torch.randn(1, 1, 8, 8)
    with torch.no_grad():
        torch.testing.assert_close(loaded_model(x), model(x))


def test_checkpoint_dx_hr_default_none(tmp_path):
    spec = ModelSpec(
        name="edsr",
        hparams={"filters": 8, "n_resblocks": 1},
        scale=2,
        in_channels=3,
        out_channels=3,
    )
    model = build_model({"name": spec.name, **spec.hparams}, 3, 3, 2)
    ckpt_path = tmp_path / "last.pt"
    save_checkpoint(
        ckpt_path,
        model=model,
        model_spec=spec,
        normalizer={"kind": "png", "scale": 255.0},
        variables=["rgb"],
        cfg={"a": 1},
    )
    ckpt = load_checkpoint(ckpt_path)
    assert ckpt["dx_hr"] is None
    assert ckpt["optimizer"] is None
