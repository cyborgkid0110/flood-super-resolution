from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from omegaconf import OmegaConf

from floodsr.config import CONFIG_DIR
from floodsr.io.png import read_png, write_png

PROJECT_ROOT = CONFIG_DIR.parent
MAIN_PY = PROJECT_ROOT / "main.py"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(MAIN_PY), *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )


def _setup_synth_png(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    cfg_dir = tmp_path / "configs"
    (cfg_dir / "model").mkdir(parents=True)
    (cfg_dir / "data").mkdir(parents=True)
    shutil.copy(CONFIG_DIR / "base.yaml", cfg_dir / "base.yaml")
    OmegaConf.save(
        {"name": "edsr", "scale": "auto", "in_channels": "auto", "out_channels": "auto", "filters": 8, "n_resblocks": 1, "res_scale": 1.0},
        cfg_dir / "model" / "tiny.yaml",
    )
    hr_dir, lr_dir = tmp_path / "raw" / "hr", tmp_path / "raw" / "lr"
    rng = np.random.default_rng(0)
    for i in range(4):
        write_png(hr_dir / f"{i}.png", rng.integers(0, 256, (3, 16, 16), dtype=np.uint8))
        write_png(lr_dir / f"{i}.png", rng.integers(0, 256, (3, 8, 8), dtype=np.uint8))
    OmegaConf.save(
        {
            "name": "synth_png",
            "source": "png",
            "archive": None,
            "hr_dir": str(hr_dir),
            "lr_dir": str(lr_dir),
            "split": {"mode": "random", "ratios": {"train": 0.5, "val": 0.5}, "seed": 42},
            "patch_lr": None,
            "colormap": None,
        },
        cfg_dir / "data" / "synth_png.yaml",
    )
    return cfg_dir, tmp_path / "prep", tmp_path / "runs", lr_dir / "0.png"


def test_cli_end_to_end_png(tmp_path):
    cfg_dir, prep, runs, sample_lr = _setup_synth_png(tmp_path)

    r_prep = _run_cli("--config-dir", str(cfg_dir), "prepare", "data=synth_png", f"paths.prepared_dir={prep}")
    assert r_prep.returncode == 0, r_prep.stderr
    assert (prep / "synth_png" / "manifest.yaml").exists()

    r_train = _run_cli(
        "--config-dir", str(cfg_dir), "train", "model=tiny", "data=synth_png",
        f"paths.prepared_dir={prep}", f"paths.runs_dir={runs}",
        "train.epochs=1", "train.steps_per_epoch=1", "train.batch_size=1",
        "system.device=cpu", "system.num_workers=0", "system.amp_dtype=off",
    )
    assert r_train.returncode == 0, r_train.stderr
    run_dirs = [p for p in runs.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    ckpt = run_dirs[0] / "checkpoints" / "best.pt"
    assert ckpt.exists() and (run_dirs[0] / "metrics.csv").exists()

    r_val = _run_cli(
        "--config-dir", str(cfg_dir), "validate", f"ckpt={ckpt}",
        "system.device=cpu", "system.num_workers=0", "eval.save_figures=0",
    )
    assert r_val.returncode == 0, r_val.stderr
    assert (run_dirs[0] / "eval_val" / "summary.csv").exists()

    out_png = tmp_path / "sr_0.png"
    r_inf = _run_cli(
        "--config-dir", str(cfg_dir), "infer", f"ckpt={ckpt}",
        f"input={sample_lr}", f"output={out_png}", "system.device=cpu",
    )
    assert r_inf.returncode == 0, r_inf.stderr
    assert out_png.exists() and read_png(out_png).shape == (3, 16, 16)


def test_cli_bad_scale_exits_2(tmp_path):
    cfg_dir, prep, runs, _ = _setup_synth_png(tmp_path)
    assert _run_cli("--config-dir", str(cfg_dir), "prepare", "data=synth_png", f"paths.prepared_dir={prep}").returncode == 0

    r = _run_cli(
        "--config-dir", str(cfg_dir), "train", "model=tiny", "data=synth_png", "model.scale=8",
        f"paths.prepared_dir={prep}", f"paths.runs_dir={runs}", "system.device=cpu",
    )
    assert r.returncode == 2
    lines = [line for line in r.stderr.splitlines() if line.strip()]
    assert len(lines) == 1 and "scale" in lines[0].lower()


def test_cli_data_prep_error_exits_2(tmp_path):
    cfg_dir, prep, _, _ = _setup_synth_png(tmp_path)
    r = _run_cli(
        "--config-dir", str(cfg_dir), "prepare", "data=synth_png",
        f"data.hr_dir={tmp_path / 'missing'}", f"paths.prepared_dir={prep}",
    )
    assert r.returncode == 2
    lines = [line for line in r.stderr.splitlines() if line.strip()]
    assert len(lines) == 1 and "missing" in lines[0]


def test_cli_unknown_registry_model_exits_2(tmp_path):
    cfg_dir, prep, runs, _ = _setup_synth_png(tmp_path)
    assert _run_cli("--config-dir", str(cfg_dir), "prepare", "data=synth_png", f"paths.prepared_dir={prep}").returncode == 0
    OmegaConf.save(
        {"name": "no_such_model", "scale": "auto", "in_channels": "auto", "out_channels": "auto"},
        cfg_dir / "model" / "bogus.yaml",
    )
    r = _run_cli(
        "--config-dir", str(cfg_dir), "train", "model=bogus", "data=synth_png",
        f"paths.prepared_dir={prep}", f"paths.runs_dir={runs}", "system.device=cpu",
    )
    assert r.returncode == 2
    lines = [line for line in r.stderr.splitlines() if line.strip()]
    assert len(lines) == 1 and "no_such_model" in lines[0]


def _attach_epsg(path: Path, epsg: str) -> None:
    import netCDF4

    with netCDF4.Dataset(path, "a") as ds:
        proj = ds.createVariable("projected_coordinate_system", "i4")
        proj.EPSG_code = epsg
        if "mesh2d" in ds.variables:
            ds.variables["mesh2d"].grid_mapping = "projected_coordinate_system"


def test_source_crs_reads_epsg_and_missing(tmp_path):
    from floodsr.io.dflowfm import source_crs
    from ugrid_fixtures import make_ugrid_map

    times = np.array(["2020-01-01T00:00:00"], dtype="datetime64[ns]")
    plain = make_ugrid_map(tmp_path / "plain", 1, False, times, dx=2.0)
    assert source_crs(plain) is None

    proj_file = make_ugrid_map(tmp_path / "proj", 1, False, times, dx=2.0)
    _attach_epsg(proj_file, "EPSG:32140")
    assert source_crs(proj_file) == "EPSG:32140"
    assert source_crs(proj_file.parent) == "EPSG:32140"


def test_source_crs_falls_back_to_wkt(tmp_path):
    import netCDF4
    from floodsr.io.dflowfm import source_crs

    wkt = 'GEOGCS["WGS 84",AUTHORITY["EPSG","4326"]]'
    p_crs_wkt = tmp_path / "a_map.nc"
    with netCDF4.Dataset(p_crs_wkt, "w") as ds:
        v = ds.createVariable("projected_coordinate_system", "i4")
        v.crs_wkt = wkt
    assert source_crs(p_crs_wkt) == wkt

    p_wkt = tmp_path / "b_map.nc"
    with netCDF4.Dataset(p_wkt, "w") as ds:
        v = ds.createVariable("projected_coordinate_system", "i4")
        v.wkt = wkt
    assert source_crs(p_wkt) == wkt


def test_infer_dflowfm_dir_preserves_source_crs(tmp_path):
    from floodsr.config import load_config
    from floodsr.data.scale import ModelSpec
    from floodsr.engine.checkpoint import save_checkpoint
    from floodsr.engine.inference import infer
    from floodsr.io.gridnc import GridNcReader
    from floodsr.models import build_model
    from ugrid_fixtures import make_ugrid_map

    times = np.array(["2020-01-01T00:00:00", "2020-01-01T01:00:00"], dtype="datetime64[ns]")
    lr_dir = tmp_path / "dflowfm_lr"
    for part in make_ugrid_map(lr_dir, 2, True, times, dx=2.0):
        _attach_epsg(part, "EPSG:32140")

    hp = {"filters": 8, "n_resblocks": 1, "res_scale": 1.0}
    model = build_model({"name": "edsr", **hp}, 1, 1, 2).eval()
    ckpt = save_checkpoint(
        tmp_path / "run" / "checkpoints" / "best.pt",
        model=model,
        model_spec=ModelSpec("edsr", hp, 2, 1, 1),
        normalizer={"kind": "depth", "scale": 2.0},
        variables=["depth"],
        cfg={},
        dx_hr=1.0,
    )
    out = tmp_path / "sr.nc"
    cfg = load_config([f"ckpt={ckpt}", f"input={lr_dir}", f"output={out}", "system.device=cpu", "system.amp_dtype=off"])
    infer(cfg)
    with GridNcReader(out) as r:
        assert r.spec.crs == "EPSG:32140"
        assert r.attrs["crs"] == "EPSG:32140"
        assert np.array_equal(r.times, times)

