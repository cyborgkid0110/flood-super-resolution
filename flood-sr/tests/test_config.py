import pytest
import torch

from floodsr import registry
from floodsr.config import CONFIG_DIR, load_config
from floodsr.engine.amp import amp_dtype


@pytest.fixture
def cfg_dir(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "base.yaml").write_text("train:\n  batch_size: 4\n")
    (tmp_path / "model" / "m.yaml").write_text("name: m\nfilters: 8\n")
    (tmp_path / "data" / "d.yaml").write_text("source: png\n")
    return tmp_path


def test_merge_order(cfg_dir):
    cfg = load_config(["model=m", "data=d", "train.batch_size=2", "model.filters=16"], cfg_dir)
    assert cfg.train.batch_size == 2
    assert cfg.model.filters == 16
    assert cfg.model.name == "m"
    assert cfg.data.source == "png"


def test_unknown_group_file_raises(cfg_dir):
    with pytest.raises(FileNotFoundError, match="nope"):
        load_config(["model=nope"], cfg_dir)


def test_top_level_keys(cfg_dir):
    assert load_config(["ckpt=a.pt"], cfg_dir).ckpt == "a.pt"


@pytest.mark.parametrize("arg", ["oops", "=4", "train..batch_size=2", "train.=2"])
def test_bad_arg_raises(cfg_dir, arg):
    with pytest.raises(ValueError):
        load_config([arg], cfg_dir)


def test_registry_unknown_lists_known():
    registry.register_model("x_test")(object)
    with pytest.raises(KeyError, match="x_test"):
        registry.get_model_cls("y_test")


def test_real_base_config_loads():
    cfg = load_config([], CONFIG_DIR)
    assert cfg.train.lr_schedule.lrs == [1.0e-4, 5.0e-5]
    assert cfg.system.amp_dtype == "auto"
    assert "amp" not in cfg.system


@pytest.mark.parametrize(("value", "expected"), [("off", None), ("fp16", torch.float16), ("bf16", torch.bfloat16), ("auto", torch.bfloat16)])
def test_amp_dtype_cli_override_resolves(monkeypatch, value, expected):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: (8, 0))
    cfg = load_config([f"system.amp_dtype={value}"], CONFIG_DIR)
    assert amp_dtype(torch.device("cuda"), cfg.system.amp_dtype) is expected
