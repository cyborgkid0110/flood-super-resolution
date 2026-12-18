import netCDF4
import numpy as np
from omegaconf import OmegaConf
import pytest

from floodsr.config import load_config
from floodsr.data.manifest import Manifest
from floodsr.data.prepare import prepare
from floodsr.errors import DataPrepError
from floodsr.io.gridnc import GridNcReader
from ugrid_fixtures import make_ugrid_map


START = np.datetime64("2026-01-01")
TIMES = START + np.arange(5) * np.timedelta64(60, "s")


@pytest.fixture
def cfg(tmp_path):
    config = load_config(["data=dflowfm_example"])
    config.paths.prepared_dir = str(tmp_path / "prepared")
    config.data.events = [
        {
            "name": name,
            "hr": str(make_ugrid_map(tmp_path / name / "hr", 1, False, TIMES, 1)),
            "lr": str(tmp_path / name / "lr"),
            "split": split,
        }
        for name, split in [("storm_a", "train"), ("storm_b", "val")]
    ]
    for event in config.data.events:
        make_ugrid_map(
            tmp_path / event.name / "lr",
            2,
            True,
            TIMES[::2] + np.timedelta64(1, "s"),
            4,
        )
    with netCDF4.Dataset(config.data.events[1].hr, "r+") as ds:
        ds["mesh2d_waterdepth"][:] *= 100
    return config


def test_prepare_dflowfm_outputs(cfg):
    manifest = Manifest.load(prepare(cfg))
    assert manifest.source == "grid"
    assert (manifest.scale, manifest.channels, manifest.variables) == (4, 1, ["depth"])
    assert manifest.meta["dx_hr"] == 1.0
    for entries in manifest.splits.values():
        for event in entries:
            with GridNcReader(event["hr"]) as hr, GridNcReader(event["lr"]) as lr:
                assert lr.spec.refine(4) == hr.spec
                np.testing.assert_array_equal(hr.times, TIMES[::2])
                np.testing.assert_array_equal(lr.times, hr.times)
                assert event["t_indices"] == [0, 1, 2]
                assert hr.read(0)[0, -1, 0] in (1, 100)
                assert np.isnan(hr.read(0)[0, 0, 0])
                np.testing.assert_array_equal(lr.read(1)[0], [[2.0, 3.0]])


def test_prepare_by_event_split(cfg):
    splits = Manifest.load(prepare(cfg)).splits
    assert [entry["event"] for entry in splits["train"]] == ["storm_a"]
    assert [entry["event"] for entry in splits["val"]] == ["storm_b"]


def test_prepare_depth_scale_auto(cfg):
    manifest = Manifest.load(prepare(cfg))
    expected = np.percentile(
        [
            [1 + t, 2 + t, 3 + t, 4 + t, 0, 0, 7 + t, 8 + t, 9 + t, 10 + t, 0, 0]
            for t in (0, 2, 4)
        ],
        99.9,
    )
    assert manifest.normalizer["kind"] == "depth"
    np.testing.assert_allclose(manifest.normalizer["scale"], expected, rtol=1e-6)


def test_prepare_idempotent(cfg):
    path = prepare(cfg)
    original_yaml = path.read_text()
    original_data = {}
    for entries in Manifest.load(path).splits.values():
        for entry in entries:
            for side in ("hr", "lr"):
                with GridNcReader(entry[side]) as reader:
                    original_data[entry[side]] = [reader.read(t) for t in entry["t_indices"]]
    assert prepare(cfg) == path
    assert path.read_text() == original_yaml
    for grid_path, data in original_data.items():
        with GridNcReader(grid_path) as reader:
            for t, values in enumerate(data):
                np.testing.assert_array_equal(reader.read(t), values)


def test_prepare_dx_conflict(cfg):
    cfg.data.dx_lr = 8
    with pytest.raises(DataPrepError, match="dx_lr"):
        prepare(cfg)


def test_prepare_reads_source_epsg_code(cfg):
    with netCDF4.Dataset(cfg.data.events[0].hr, "r+") as ds:
        projection = ds.createVariable("projected_coordinate_system", "i4")
        projection.EPSG_code = "EPSG:32140"
        ds["mesh2d_waterdepth"].grid_mapping = "projected_coordinate_system"

    manifest = Manifest.load(prepare(cfg))
    entry = manifest.splits["train"][0]
    with GridNcReader(entry["hr"]) as hr, GridNcReader(entry["lr"]) as lr:
        assert hr.spec.crs == lr.spec.crs == "EPSG:32140"
    with GridNcReader(manifest.splits["val"][0]["hr"]) as hr:
        assert hr.spec.crs is None


def test_prepare_bbox_includes_owned_faces_across_partition_seam(cfg):
    cfg.data.bbox = [0, 0, 24, 8]
    cfg.data.crs = "EPSG:32615"
    cfg.data.scale = None
    cfg.data.dx_lr = 4
    cfg.data.variables.level = "mesh2d_waterlevel"
    manifest = Manifest.load(prepare(cfg))
    assert manifest.scale == 4
    assert manifest.variables == ["depth", "level"]
    entry = manifest.splits["train"][0]
    with GridNcReader(entry["hr"]) as hr, GridNcReader(entry["lr"]) as lr:
        assert hr.spec.bounds == (0, 0, 24, 8)
        assert hr.spec.crs == "EPSG:32615"
        depth, level = lr.read(0)
        np.testing.assert_array_equal(depth, [[7, 8, 9, 10, 0, 0], [1, 2, 3, 4, 0, 0]])
        np.testing.assert_array_equal(level, depth + 10)


def test_prepare_drops_leading_dry_steps_and_clamps_depth(cfg, caplog):
    with netCDF4.Dataset(cfg.data.events[0].hr, "r+") as ds:
        ds["mesh2d_waterdepth"][0, :] = -1
        ds["mesh2d_waterdepth"][2, 0] = -1
        ds["mesh2d_waterdepth"][4, :] = 0
    entry = Manifest.load(prepare(cfg)).splits["train"][0]
    with GridNcReader(entry["hr"]) as hr, GridNcReader(entry["lr"]) as lr:
        np.testing.assert_array_equal(hr.times, TIMES[[2, 4]])
        np.testing.assert_array_equal(lr.times, hr.times)
        assert entry["t_indices"] == [0, 1]
        assert hr.read(0)[0, -1, 0] == 0
        assert np.nanmax(hr.read(1)) == 0
    assert "negative" in caplog.text


@pytest.mark.parametrize("mode", ["by_time", "random"])
def test_prepare_timestep_splits(cfg, mode):
    cfg.data.split = OmegaConf.create(
        {"mode": mode, "ratios": {"train": 2, "val": 1}, "seed": 42}
    )
    splits = Manifest.load(prepare(cfg)).splits
    assert sum(len(e["t_indices"]) for e in splits["train"]) == 4
    assert sum(len(e["t_indices"]) for e in splits["val"]) == 2
    for event in cfg.data.events:
        train, val = (
            {t for e in splits[split] if e["event"] == event.name for t in e["t_indices"]}
            for split in ("train", "val")
        )
        assert train.isdisjoint(val)
        assert train | val == {0, 1, 2}
        if mode == "by_time":
            assert max(train) < min(val)
