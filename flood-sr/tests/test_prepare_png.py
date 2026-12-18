import logging
import zipfile

import numpy as np
import pytest
from omegaconf import OmegaConf
from PIL import Image

from floodsr.data.manifest import Manifest
from floodsr.data.prepare import prepare, prepare_png
from floodsr.errors import ScaleMismatchError


def _save(path, arr, mode):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode=mode).save(path)


def make_png_zip(tmp_path, n_hr=10, n_lr=12, lr_size=8, odd_lr=None):
    src = tmp_path / "src"
    rng = np.random.default_rng(0)
    for i in range(n_hr):
        _save(src / "x1" / f"{i:03d}.png", rng.integers(0, 256, (32, 32, 4), dtype=np.uint8), "RGBA")
    for i in range(n_lr):
        size = 16 if i == odd_lr else lr_size
        _save(src / "x4" / f"{i:03d}.png", rng.integers(0, 256, (size, size, 3), dtype=np.uint8), "RGB")
    archive = tmp_path / "pairs.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for p in sorted(src.rglob("*.png")):
            zf.write(p, p.relative_to(src).as_posix())
    return archive


def png_cfg(archive, **overrides):
    cfg = {
        "name": "png_test",
        "source": "png",
        "archive": str(archive),
        "hr_dir": "x1",
        "lr_dir": "x4",
        "split": {"mode": "random", "ratios": {"train": 0.7, "val": 0.3}, "seed": 42},
        "colormap": None,
    }
    cfg.update(overrides)
    return OmegaConf.create(cfg)


def test_prepare_png_pairs_and_split(tmp_path, caplog):
    archive = make_png_zip(tmp_path)
    with caplog.at_level(logging.WARNING):
        m = prepare_png(png_cfg(archive), tmp_path / "out")
    assert m.source == "png"
    assert m.scale == 4
    assert m.channels == 3
    assert len(m.splits["train"]) == 7 and len(m.splits["val"]) == 3
    names = [e["name"] for s in m.splits.values() for e in s]
    assert len(set(names)) == 10
    assert set(m.splits["train"][0]) == {"name", "hr", "lr"}
    assert m.normalizer == {"kind": "png", "scale": 255.0}
    assert "010" in caplog.text and "011" in caplog.text

    m2 = prepare_png(png_cfg(archive), tmp_path / "out2")
    assert [e["name"] for e in m2.splits["train"]] == [e["name"] for e in m.splits["train"]]
    m3 = prepare_png(png_cfg(archive, split={"mode": "random", "ratios": {"train": 0.7, "val": 0.3}, "seed": 7}), tmp_path / "out3")
    assert [e["name"] for e in m3.splits["train"]] != [e["name"] for e in m.splits["train"]]


def test_prepare_png_counts_take_precedence(tmp_path):
    archive = make_png_zip(tmp_path)
    split = {"mode": "random", "ratios": {"train": 0.7, "val": 0.3}, "counts": {"train": 5, "val": 4}, "seed": 1}
    m = prepare_png(png_cfg(archive, split=split), tmp_path / "out")
    assert len(m.splits["train"]) == 5 and len(m.splits["val"]) == 4


def test_prepare_png_scale_mismatch(tmp_path):
    archive = make_png_zip(tmp_path, odd_lr=3)
    with pytest.raises(ScaleMismatchError) as err:
        prepare_png(png_cfg(archive), tmp_path / "out")
    assert "003" in str(err.value)


def test_prepare_png_colormap_gives_depth_channel(tmp_path):
    archive = make_png_zip(tmp_path)
    cmap = {"name": "turbo", "vmin": 0.0, "vmax": 2.0}
    m = prepare_png(png_cfg(archive, colormap=cmap), tmp_path / "out")
    assert m.channels == 1
    assert m.variables == ["depth"]
    assert m.normalizer == {"kind": "depth", "scale": 2.0}
    assert m.meta["colormap"] == cmap


def test_prepare_png_skips_extracted_archive(tmp_path):
    archive = make_png_zip(tmp_path)
    out = tmp_path / "out"
    m1 = prepare_png(png_cfg(archive), out)
    probe = next(out.rglob("000.png"))
    stamp = probe.stat().st_mtime_ns
    archive.unlink()
    m2 = prepare_png(png_cfg(archive), out)
    assert probe.stat().st_mtime_ns == stamp
    assert m2.splits == m1.splits


def test_manifest_roundtrip(tmp_path):
    m = Manifest(
        source="grid",
        scale=4,
        channels=1,
        variables=["depth"],
        normalizer={"kind": "depth", "scale": 1.5},
        splits={"train": [{"event": "a", "hr": "/x/hr.nc", "lr": "/x/lr.nc", "t_indices": [0, 1, 2]}], "val": []},
        meta={"note": "hi"},
    )
    path = tmp_path / "sub" / "manifest.yaml"
    m.save(path)
    assert Manifest.load(path) == m


def test_prepare_writes_manifest_under_prepared_dir(tmp_path):
    archive = make_png_zip(tmp_path)
    cfg = OmegaConf.create({"paths": {"prepared_dir": str(tmp_path / "prepared")}, "data": png_cfg(archive)})
    path = prepare(cfg)
    assert path == tmp_path / "prepared" / "png_test" / "manifest.yaml"
    assert Manifest.load(path).scale == 4
    assert prepare(cfg) == path


def test_prepare_unknown_source(tmp_path):
    cfg = OmegaConf.create({"paths": {"prepared_dir": str(tmp_path)}, "data": {"name": "x", "source": "nope"}})
    with pytest.raises(KeyError):
        prepare(cfg)
