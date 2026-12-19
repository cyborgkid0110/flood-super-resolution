import csv
import subprocess
import sys

import netCDF4
import numpy as np
import pytest

from floodsr.config import CONFIG_DIR
from floodsr.data.manifest import Manifest
from floodsr.data.scale import ModelSpec
from floodsr.engine.checkpoint import save_checkpoint
from floodsr.io.dflowfm import source_crs
from floodsr.io.gridnc import GridNcWriter, GridSpec
from floodsr.io.png import write_png
from floodsr.models import build_model


PROJECT = CONFIG_DIR.parent


def cli(*args):
    return subprocess.run(
        [sys.executable, str(PROJECT / "main.py"), *args],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        timeout=40,
    )


def assert_cli_error(result, text):
    assert result.returncode == 2, result.stderr
    lines = [line for line in result.stderr.splitlines() if line.strip()]
    assert len(lines) == 1 and text in lines[0].lower(), result.stderr
    assert "Traceback" not in result.stderr


def test_cli_help_and_no_args():
    result = cli("--help")
    assert result.returncode == 0 and not result.stderr
    assert all(command in result.stdout for command in ("prepare", "train", "validate", "infer"))

    result = cli()
    assert result.returncode == 2
    assert "usage:" in result.stderr.lower() and "required" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("args", "text"),
    [
        (["train", "model=unknown_qa_model", "data=portland_png"], "unknown_qa_model"),
        (["prepare", "data=unknown_qa_data"], "unknown_qa_data"),
        (["validate"], "ckpt"),
        (["prepare", "data=portland_png", "malformed"], "malformed"),
        (["prepare", "data=portland_png", "paths..prepared_dir=/tmp"], "paths..prepared_dir"),
    ],
)
def test_cli_errors_are_one_line(args, text):
    assert_cli_error(cli(*args), text)


def test_cli_nonexistent_checkpoint_path_is_one_line(tmp_path):
    assert_cli_error(cli("validate", f"ckpt={tmp_path / 'missing.pt'}"), "missing.pt")


def test_cli_keeps_traceback_for_unexpected_train_failure():
    code = """
import main

def broken_train(_config):
    raise RuntimeError("synthetic internal training failure")

main.train = broken_train
raise SystemExit(main.main(["train", "model=resunet", "data=portland_png"]))
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT, capture_output=True, text=True, timeout=40
    )
    assert result.returncode == 1, result.stderr
    assert "Traceback (most recent call last)" in result.stderr
    assert "RuntimeError: synthetic internal training failure" in result.stderr


def construct_checkpoint(path, manifest, cfg, *, dx_hr=None):
    hparams = {"filters": 4, "n_resblocks": 1}
    spec = ModelSpec("edsr", hparams, manifest.scale, manifest.channels, manifest.channels)
    model = build_model({"name": spec.name, **hparams}, spec.in_channels, spec.out_channels, spec.scale)
    save_checkpoint(path, model=model, model_spec=spec, normalizer=manifest.normalizer,
                    variables=manifest.variables, cfg=cfg, dx_hr=dx_hr)


def test_cli_reports_model_scale_mismatch(tmp_path):
    manifest = Manifest("png", 4, 3, ["r", "g", "b"], {"kind": "png", "scale": 255}, {})
    manifest.save(tmp_path / "portland_png" / "manifest.yaml")
    result = cli(
        "train", "model=resunet", "data=portland_png", "model.scale=2",
        f"paths.prepared_dir={tmp_path}", "system.device=cpu",
    )
    assert_cli_error(result, "scale")
    assert "2" in result.stderr and "4" in result.stderr


def test_cli_rejects_same_grid_input_and_output(tmp_path):
    path, ckpt = tmp_path / "input.nc", tmp_path / "best.pt"
    spec = GridSpec(100, 200, 2.0, 4, 4)
    with GridNcWriter(path, spec, ["depth"], np.array(["2026-01-01"], dtype="datetime64[D]")) as writer:
        writer.write(0, {"depth": np.ones((4, 4), dtype=np.float32)})
    manifest = Manifest("grid", 2, 1, ["depth"], {"kind": "depth", "scale": 1.0}, {})
    construct_checkpoint(ckpt, manifest, {}, dx_hr=1.0)
    before = path.read_bytes()
    result = cli("infer", f"ckpt={ckpt}", f"input={path}", f"output={path}", "system.device=cpu")
    assert path.read_bytes() == before
    assert_cli_error(result, "input")


def test_validate_restores_checkpoint_data_with_nested_override(tmp_path):
    hr = tmp_path / "hr.png"
    lr = tmp_path / "lr.png"
    ckpt = tmp_path / "best.pt"
    output = tmp_path / "eval"
    write_png(hr, np.full((3, 16, 16), 60, dtype=np.uint8))
    write_png(lr, np.full((3, 8, 8), 60, dtype=np.uint8))
    entry = {"name": "one", "hr": str(hr), "lr": str(lr)}
    manifest = Manifest("png", 2, 3, ["r", "g", "b"], {"kind": "png", "scale": 255}, {"val": [entry]})
    prep = tmp_path / "prep"
    manifest.save(prep / "from-checkpoint" / "manifest.yaml")
    construct_checkpoint(
        ckpt, manifest, {"data": {"name": "from-checkpoint", "patch_lr": None}, "paths": {"prepared_dir": str(prep)}}
    )
    result = cli("validate", f"ckpt={ckpt}", "data.patch_lr=4", f"output={output}",
                 "system.device=cpu", "system.num_workers=0", "eval.save_figures=0")
    assert result.returncode == 0, result.stderr
    with (output / "per_sample.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 8


def test_source_crs_reads_embedded_wkt_without_epsg_attribute(tmp_path):
    path = tmp_path / "grid_map.nc"
    wkt = (
        'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
        'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]'
    )
    with netCDF4.Dataset(path, "w") as nc:
        projection = nc.createVariable("projected_coordinate_system", "i4")
        projection.crs_wkt = wkt

    assert source_crs(path) in (wkt, "EPSG:4326")
