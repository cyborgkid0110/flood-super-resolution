import logging
import subprocess
import sys

import numpy as np
import pytest
import torch

from floodsr.config import CONFIG_DIR, load_config
from floodsr.data.manifest import Manifest
from floodsr.data.scale import ModelSpec
from floodsr.engine import evaluator, inference, trainer
from floodsr.engine.amp import amp_dtype, autocast_ctx
from floodsr.engine.checkpoint import load_checkpoint, save_checkpoint
from floodsr.errors import UsageError
from floodsr.io.png import write_png
from floodsr.models import build_model

PROJECT = CONFIG_DIR.parent


def _cli(*args: str):
    return subprocess.run(
        [sys.executable, str(PROJECT / "main.py"), *args],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _tiny_png_manifest(root, name: str = "tiny_amp", scale: int = 2) -> Manifest:
    rng = np.random.default_rng(0)
    splits = {}
    for split in ("train", "val"):
        lr = rng.integers(0, 256, (3, 8, 8), dtype=np.uint8)
        lr_p, hr_p = root / f"{split}_lr.png", root / f"{split}_hr.png"
        write_png(lr_p, lr)
        write_png(hr_p, lr.repeat(scale, axis=1).repeat(scale, axis=2))
        splits[split] = [{"name": split, "lr": str(lr_p), "hr": str(hr_p)}]
    manifest = Manifest(
        source="png", scale=scale, channels=3, variables=["r", "g", "b"],
        normalizer={"kind": "png", "scale": 255.0}, splits=splits,
    )
    manifest.save(root / name / "manifest.yaml")
    return manifest


def test_base_config_uses_single_amp_dtype_switch():
    cfg = load_config([], CONFIG_DIR)
    assert cfg.system.amp_dtype == "auto"
    assert "amp" not in cfg.system


@pytest.mark.parametrize(
    ("cap", "setting", "expected"),
    [
        ((7, 0), "auto", torch.float16),
        ((7, 5), "auto", torch.float16),
        ((8, 0), "auto", torch.bfloat16),
        ((8, 9), "auto", torch.bfloat16),
        ((7, 0), "fp16", torch.float16),
        ((8, 9), "fp16", torch.float16),
        ((8, 0), "bf16", torch.bfloat16),
        ((7, 0), "off", None),
        ((8, 0), False, None),
    ],
)
def test_amp_dtype_matrix_and_indexed_cuda_device(monkeypatch, cap, setting, expected):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: cap)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *_a, **_k: True)
    assert amp_dtype(torch.device("cuda"), setting) is expected
    assert amp_dtype(torch.device("cuda:0"), setting) is expected


@pytest.mark.parametrize("bad", ["fp32", "FP16", "BF16", "true", True, 0, 1, None, ""])
def test_amp_dtype_rejects_invalid_settings_on_cpu_and_cuda(monkeypatch, bad):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: (8, 0))
    for device in (torch.device("cpu"), torch.device("cuda")):
        with pytest.raises(UsageError, match="amp_dtype"):
            amp_dtype(device, bad)


@pytest.mark.parametrize("cap", [(6, 1), (7, 0), (7, 5)])
def test_explicit_bf16_rejected_below_sm80(monkeypatch, cap):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: cap)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *_a, **_k: True)
    with pytest.raises(UsageError, match="bf16"):
        amp_dtype(torch.device("cuda"), "bf16")


def test_cli_rejects_invalid_amp_dtype_with_exit_2(tmp_path):
    _tiny_png_manifest(tmp_path)
    result = _cli(
        "train", "model=edsr", "data.name=tiny_amp",
        "model.filters=4", "model.n_resblocks=1",
        f"paths.prepared_dir={tmp_path}", f"paths.runs_dir={tmp_path / 'runs'}",
        "system.device=cpu", "system.num_workers=0", "system.amp_dtype=fp32",
        "train.epochs=1", "train.steps_per_epoch=1", "train.batch_size=1",
    )
    assert result.returncode == 2, result.stderr
    lines = [line for line in result.stderr.splitlines() if line.strip()]
    assert len(lines) == 1 and "amp_dtype" in lines[0]
    assert "Traceback" not in result.stderr


def test_cli_accepts_yaml_bare_off_on_cpu(tmp_path):
    _tiny_png_manifest(tmp_path)
    result = _cli(
        "train", "model=edsr", "data.name=tiny_amp",
        "model.filters=4", "model.n_resblocks=1",
        f"paths.prepared_dir={tmp_path}", f"paths.runs_dir={tmp_path / 'runs'}",
        "system.device=cpu", "system.num_workers=0", "system.amp_dtype=off",
        "train.epochs=1", "train.steps_per_epoch=1", "train.batch_size=1",
    )
    assert result.returncode == 0, result.stderr
    assert "amp dtype: off" in result.stderr


def test_trainer_uses_grad_scaler_only_for_fp16(tmp_path, monkeypatch, caplog):
    _tiny_png_manifest(tmp_path)
    cfg = load_config(
        [
            "model=edsr", "data.name=tiny_amp",
            "model.filters=4", "model.n_resblocks=1",
            f"paths.prepared_dir={tmp_path}", f"paths.runs_dir={tmp_path / 'runs_fp16'}",
            "system.device=cpu", "system.num_workers=0", "system.amp_dtype=auto",
            "train.epochs=1", "train.steps_per_epoch=1", "train.batch_size=1",
        ],
        CONFIG_DIR,
    )
    monkeypatch.setattr(trainer, "amp_dtype", lambda *_a: torch.float16)
    monkeypatch.setattr(trainer, "autocast_ctx", lambda *_a: autocast_ctx(torch.device("cpu"), None))
    with caplog.at_level(logging.INFO, logger=trainer.__name__):
        run_fp16 = trainer.train(cfg)
    assert "torch.float16 (GradScaler)" in caplog.text
    assert load_checkpoint(run_fp16 / "checkpoints" / "last.pt")["scaler"] is not None

    caplog.clear()
    cfg.paths.runs_dir = str(tmp_path / "runs_bf16")
    monkeypatch.setattr(trainer, "amp_dtype", lambda *_a: torch.bfloat16)
    with caplog.at_level(logging.INFO, logger=trainer.__name__):
        run_bf16 = trainer.train(cfg)
    assert "torch.bfloat16" in caplog.text and "GradScaler" not in caplog.text
    bf16_ckpt = run_bf16 / "checkpoints" / "last.pt"
    assert load_checkpoint(bf16_ckpt)["scaler"] is None

    # Resuming a no-scaler checkpoint into an fp16 run must succeed cleanly.
    cfg.resume = str(bf16_ckpt)
    cfg.train.epochs = 2
    monkeypatch.setattr(trainer, "amp_dtype", lambda *_a: torch.float16)
    resumed = trainer.train(cfg)
    assert load_checkpoint(resumed / "checkpoints" / "last.pt")["epoch"] == 2
    assert load_checkpoint(resumed / "checkpoints" / "last.pt")["scaler"] is not None


def test_legacy_checkpoint_with_old_system_amp_validates_and_infers(tmp_path):
    manifest = _tiny_png_manifest(tmp_path)
    hparams = {"filters": 4, "n_resblocks": 1}
    spec = ModelSpec("edsr", hparams, 2, 3, 3)
    model = build_model({"name": "edsr", **hparams}, 3, 3, 2)
    ckpt = tmp_path / "run" / "checkpoints" / "best.pt"
    legacy_cfg = {
        "paths": {"prepared_dir": str(tmp_path)},
        "system": {"device": "cuda", "num_workers": 0, "seed": 42, "amp": True},
        "data": {"name": "tiny_amp"},
    }
    save_checkpoint(
        ckpt, model=model, model_spec=spec, normalizer=manifest.normalizer,
        variables=manifest.variables, cfg=legacy_cfg,
    )
    res_val = _cli("validate", f"ckpt={ckpt}", "system.device=cpu", "system.num_workers=0", "eval.save_figures=0")
    assert res_val.returncode == 0, res_val.stderr
    out_png = tmp_path / "sr.png"
    res_inf = _cli(
        "infer", f"ckpt={ckpt}", f"input={tmp_path / 'val_lr.png'}", f"output={out_png}",
        "system.device=cpu", "system.amp_dtype=off",
    )
    assert res_inf.returncode == 0, res_inf.stderr
    assert out_png.is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_real_cuda_train_and_eval_respects_amp_dtype(tmp_path, caplog):
    _tiny_png_manifest(tmp_path)
    cap = torch.cuda.get_device_capability()
    expected = torch.bfloat16 if cap >= (8, 0) else torch.float16
    cfg = load_config(
        [
            "model=edsr", "data.name=tiny_amp",
            "model.filters=4", "model.n_resblocks=1",
            f"paths.prepared_dir={tmp_path}", f"paths.runs_dir={tmp_path / 'runs'}",
            "system.device=cuda", "system.num_workers=0", "system.amp_dtype=auto",
            "train.epochs=1", "train.steps_per_epoch=1", "train.batch_size=1",
            "eval.save_figures=0",
        ],
        CONFIG_DIR,
    )
    with caplog.at_level(logging.INFO, logger=trainer.__name__):
        run_dir = trainer.train(cfg)
    assert str(expected) in caplog.text
    ckpt = run_dir / "checkpoints" / "last.pt"
    assert (load_checkpoint(ckpt)["scaler"] is not None) is (expected is torch.float16)

    eval_cfg = load_config(
        [
            f"ckpt={ckpt}", "data.name=tiny_amp", f"paths.prepared_dir={tmp_path}",
            "system.device=cuda", "system.num_workers=0", "system.amp_dtype=fp16",
            "eval.save_figures=0",
        ],
        CONFIG_DIR,
    )
    assert evaluator.evaluate(eval_cfg)["n_samples"] == 1

    out_png = tmp_path / "cuda_sr.png"
    inf_cfg = load_config(
        [
            f"ckpt={ckpt}", f"input={tmp_path / 'val_lr.png'}", f"output={out_png}",
            "system.device=cuda", "system.amp_dtype=fp16",
        ],
        CONFIG_DIR,
    )
    assert inference.infer(inf_cfg) == out_png and out_png.is_file()
