import pytest

from floodsr.config import CONFIG_DIR, load_config


@pytest.fixture
def config_dir(tmp_path):
    (tmp_path / "base.yaml").write_text(
        (CONFIG_DIR / "base.yaml").read_text(encoding="utf-8")
        + "\nmodel:\n  scale: 2\n  out_channels: auto\n",
        encoding="utf-8",
    )
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "edsr.yaml").write_text(
        "name: edsr\nscale: auto\nfilters: 128\n", encoding="utf-8"
    )
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "dflowfm_example.yaml").write_text(
        "source: dflowfm\nvariables: [depth]\n", encoding="utf-8"
    )
    return tmp_path


def test_cli_arguments_merge_groups_and_nested_overrides(config_dir):
    cfg = load_config(
        [
            "model.filters=32",
            "data=dflowfm_example",
            "model=edsr",
            "train.optimizer.betas=[0.85, 0.98]",
            "train.early_stopping.enabled=false",
            "ckpt=runs/model=edsr/best.pt",
            "input=/mnt/g/Flood Runs/event_0000_map.nc",
            "output=sr.nc",
        ],
        config_dir,
    )

    assert cfg.model.name == "edsr"
    assert cfg.model.scale == "auto"
    assert cfg.model.out_channels == "auto"
    assert cfg.model.filters == 32
    assert cfg.data.source == "dflowfm"
    assert cfg.train.optimizer.name == "adam"
    assert list(cfg.train.optimizer.betas) == [0.85, 0.98]
    assert cfg.train.early_stopping.enabled is False
    assert cfg.train.early_stopping.patience == 20
    assert cfg.ckpt == "runs/model=edsr/best.pt"
    assert cfg.input == "/mnt/g/Flood Runs/event_0000_map.nc"
    assert cfg.output == "sr.nc"


@pytest.mark.parametrize(("group", "known"), [("model", "edsr"), ("data", "dflowfm_example")])
def test_missing_group_file_identifies_selection_and_available_names(config_dir, group, known):
    with pytest.raises(FileNotFoundError) as exc_info:
        load_config([f"{group}=missing"], config_dir)

    message = str(exc_info.value)
    assert group in message
    assert "missing" in message
    assert known in message


def test_cli_lists_replace_values_and_support_mapping_elements(config_dir):
    cfg = load_config(
        [
            "data=dflowfm_example",
            "data.variables=[depth, velocity]",
            "data.events=[{name: river, scale: 4}, {name: coast, scale: 8}]",
            "train.lr_schedule.lrs=[0.001]",
            "train.lr_schedule.lrs=[0.0002, 0.0001]",
            "train.lr_schedule.milestones=[]",
        ],
        config_dir,
    )

    assert list(cfg.data.variables) == ["depth", "velocity"]
    assert cfg.data.events == [{"name": "river", "scale": 4}, {"name": "coast", "scale": 8}]
    assert list(cfg.train.lr_schedule.lrs) == [0.0002, 0.0001]
    assert list(cfg.train.lr_schedule.milestones) == []


@pytest.mark.parametrize("arg", ["=4", "train..batch_size=2"])
def test_cli_rejects_empty_override_key_segment(config_dir, arg):
    with pytest.raises(ValueError):
        load_config([arg], config_dir)
