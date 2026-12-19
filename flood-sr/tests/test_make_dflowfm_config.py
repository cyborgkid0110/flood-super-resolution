import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import yaml

from floodsr.config import CONFIG_DIR, load_config
from floodsr.data.manifest import Manifest
from floodsr.data.prepare import prepare
from ugrid_fixtures import make_ugrid_map

FLOOD_SR_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = FLOOD_SR_ROOT / "scripts" / "make_dflowfm_config.py"
EXAMPLE_CFG = yaml.safe_load((CONFIG_DIR / "data" / "dflowfm_example.yaml").read_text(encoding="utf-8"))
START = np.datetime64("2026-03-08T18:00:00")
TIMES = START + np.arange(5) * np.timedelta64(900, "s")


def _build_campaign(
    root: Path,
    event_specs: list[dict],
    *,
    split_counts: dict[str, int] | None = None,
    state_overrides: dict | None = None,
    real_ugrid: bool = False,
) -> tuple[Path, Path, Path]:
    rain_dir = root / "rain"
    runs_dir = root / "runs"
    rain_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    events_payload = []
    for spec in event_specs:
        split = spec["split"]
        counts[split] = counts.get(split, 0) + 1
        events_payload.append(
            {
                "id": spec["id"],
                "storm_id": spec.get("storm_id", f"storm_{spec['id']}"),
                "start_utc": "2026-03-08T18:00:00Z",
                "end_utc": "2026-03-08T19:00:00Z",
                "duration_s": 3600,
                "hourly_mm": [24.0],
                "total_mm": 24.0,
                "peak_mm_h": 24.0,
                "intensity_class": spec.get("intensity_class", "heavy"),
                "source": spec.get("source", "mrms"),
                "synthetic": spec.get("synthetic", False),
                "return_period_y": spec.get("return_period_y"),
                "fallback_reason": spec.get("fallback_reason"),
                "split": split,
                "bc": f"rain/{spec['id']}.bc",
                "bc_sha256": "a" * 64,
                "provenance": f"rain/provenance/{spec['id']}.json",
            }
        )

    catalog = {
        "version": 1,
        "domain": "sub1",
        "crs": "EPSG:32140",
        "dt_s": 900,
        "seed": 42,
        "split_counts": counts if split_counts is None else split_counts,
        "landuse_calibrated": False,
        "events": events_payload,
    }
    events_path = rain_dir / "events.yaml"
    events_text = yaml.safe_dump(catalog, sort_keys=False)
    events_path.write_text(events_text, encoding="utf-8")
    catalog_sha = hashlib.sha256(events_path.read_bytes()).hexdigest()

    runs_state: dict[str, dict[str, dict]] = {"coarse": {}, "fine": {}}
    for spec in event_specs:
        eid = spec["id"]
        for mesh, dx in (("coarse", 4.0), ("fine", 1.0)):
            cfg = spec.get(mesh, {})
            if cfg.get("omit_entry"):
                continue
            rel_out = f"runs/{mesh}/{eid}/dflowfm/output"
            rel_val = f"runs/{mesh}/{eid}/validation.json"
            out_dir = root / rel_out
            val_path = root / rel_val
            if cfg.get("create_output", True):
                out_dir.mkdir(parents=True, exist_ok=True)
                if cfg.get("create_map", True):
                    if real_ugrid:
                        make_ugrid_map(out_dir, 1, False, TIMES, dx)
                    else:
                        (out_dir / "DFM_0000_map.nc").write_bytes(b"fake-nc")
            if cfg.get("create_validation", True):
                val_path.parent.mkdir(parents=True, exist_ok=True)
                val_payload = cfg.get("validation_data", {"ok": True})
                if isinstance(val_payload, str):
                    val_path.write_text(val_payload, encoding="utf-8")
                else:
                    val_path.write_text(json.dumps(val_payload), encoding="utf-8")
            runs_state[mesh][eid] = {
                "status": cfg.get("status", "done"),
                "attempt": 1,
                "fingerprint": "b" * 64,
                "output": cfg.get("output_value", rel_out),
                "validation": cfg.get("validation_value", rel_val),
            }

    state = {
        "version": 1,
        "catalog_sha256": catalog_sha,
        "template_sha256": {"coarse": "c" * 64, "fine": "d" * 64},
        "max_parallel": 1,
        "runs": runs_state,
    }
    if state_overrides:
        state.update(state_overrides)
    state_path = root / "campaign_state.json"
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return events_path, runs_dir, state_path


def _run_cli(args: list[str], cwd: Path = FLOOD_SR_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def test_generates_39_event_config_matching_example_schema(tmp_path):
    specs = []
    splits = ["train"] * 24 + ["val"] * 9 + ["test"] * 6
    for i, split in enumerate(splits):
        if i < 15:
            specs.append({"id": f"obs_mrms_{i:02d}", "split": split, "source": "mrms", "synthetic": False})
        elif i < 21:
            specs.append({"id": f"obs_stage4_{i:02d}", "split": split, "source": "stage4", "synthetic": False})
        else:
            specs.append(
                {
                    "id": f"atlas14_{i:02d}",
                    "split": split,
                    "source": "atlas14",
                    "synthetic": True,
                    "return_period_y": 100,
                }
            )
    events_path, runs_dir, _ = _build_campaign(tmp_path / "sr", specs)
    out_path = tmp_path / "out" / "houston_sub1.yaml"

    proc = _run_cli(
        [
            "--events", str(events_path),
            "--runs", str(runs_dir),
            "--name", "houston_sub1",
            "--dx-hr", "4",
            "--scale", "4",
            "--crs", "EPSG:32140",
            "--bbox", "100.5", "200.0", "500.5", "600.0",
            "--out", str(out_path),
        ]
    )
    assert proc.returncode == 0, proc.stderr
    generated = yaml.safe_load(out_path.read_text(encoding="utf-8"))

    assert generated["name"] == "houston_sub1"
    assert generated["source"] == "dflowfm"
    assert generated["variables"] == EXAMPLE_CFG["variables"]
    assert generated["dx_hr"] == 4.0
    assert generated["scale"] == 4
    assert generated["dx_lr"] is None
    assert generated["bbox"] == [100.5, 200.0, 500.5, 600.0]
    assert generated["crs"] == "EPSG:32140"
    assert generated["time"] == EXAMPLE_CFG["time"]
    assert generated["split"] == {"mode": "by_event"}
    assert generated["patch_lr"] == EXAMPLE_CFG["patch_lr"]
    assert generated["sampling"] == EXAMPLE_CFG["sampling"]
    assert generated["normalize"] == EXAMPLE_CFG["normalize"]

    assert len(generated["events"]) == 39
    by_split: dict[str, int] = {}
    for ev, spec in zip(generated["events"], specs):
        assert ev["name"] == spec["id"]
        assert ev["split"] == spec["split"]
        hr_path = Path(ev["hr"])
        lr_path = Path(ev["lr"])
        assert hr_path.is_absolute()
        assert lr_path.is_absolute()
        assert hr_path == (tmp_path / "sr" / "runs" / "fine" / spec["id"] / "dflowfm" / "output").resolve()
        assert lr_path == (tmp_path / "sr" / "runs" / "coarse" / spec["id"] / "dflowfm" / "output").resolve()
        by_split[ev["split"]] = by_split.get(ev["split"], 0) + 1
    assert by_split == {"train": 24, "val": 9, "test": 6}


def test_reads_arbitrary_split_names_from_events_yaml_and_writes_stdout_when_out_omitted(tmp_path):
    specs = [
        {"id": "ev_a", "split": "fit"},
        {"id": "ev_b", "split": "holdout"},
    ]
    events_path, runs_dir, _ = _build_campaign(tmp_path / "sr", specs)

    proc = _run_cli(
        [
            "--events", str(events_path),
            "--runs", str(runs_dir),
            "--name", "custom_splits",
            "--dx-hr", "2",
            "--scale", "4",
            "--crs", "EPSG:32140",
        ]
    )
    assert proc.returncode == 0, proc.stderr
    generated = yaml.safe_load(proc.stdout)
    assert generated["bbox"] is None
    assert [(e["name"], e["split"]) for e in generated["events"]] == [
        ("ev_a", "fit"),
        ("ev_b", "holdout"),
    ]


def test_refuses_mismatched_catalog_sha256_even_with_allow_missing(tmp_path):
    specs = [{"id": "ev_a", "split": "train"}]
    events_path, runs_dir, _ = _build_campaign(
        tmp_path / "sr", specs, state_overrides={"catalog_sha256": "0" * 64}
    )

    proc = _run_cli(
        [
            "--events", str(events_path),
            "--runs", str(runs_dir),
            "--name", "bad_sha",
            "--dx-hr", "4",
            "--scale", "4",
            "--crs", "EPSG:32140",
            "--allow-missing",
        ]
    )
    assert proc.returncode != 0
    assert "catalog_sha256" in proc.stderr


def test_rejects_unknown_split_name_even_with_allow_missing(tmp_path):
    specs = [
        {"id": "ev_ok", "split": "train"},
        {"id": "ev_bad", "split": "mystery"},
    ]
    events_path, runs_dir, _ = _build_campaign(
        tmp_path / "sr", specs, split_counts={"train": 1, "val": 1}
    )

    proc = _run_cli(
        [
            "--events", str(events_path),
            "--runs", str(runs_dir),
            "--name", "bad_split",
            "--dx-hr", "4",
            "--scale", "4",
            "--crs", "EPSG:32140",
            "--allow-missing",
        ]
    )
    assert proc.returncode != 0
    assert "ev_bad" in proc.stderr
    assert "mystery" in proc.stderr


def test_fails_and_lists_all_incomplete_or_unvalidated_events_without_allow_missing(tmp_path):
    specs = [
        {"id": "ev_good", "split": "train"},
        {"id": "ev_fine_pending", "split": "train", "fine": {"status": "pending"}},
        {"id": "ev_coarse_missing_entry", "split": "val", "coarse": {"omit_entry": True}},
        {"id": "ev_no_map_nc", "split": "val", "fine": {"create_map": False}},
        {"id": "ev_no_out_dir", "split": "test", "coarse": {"create_output": False}},
        {"id": "ev_val_false", "split": "test", "fine": {"validation_data": {"ok": False}}},
        {"id": "ev_val_missing_ok", "split": "train", "coarse": {"validation_data": {"passed": True}}},
        {"id": "ev_val_missing_file", "split": "val", "fine": {"create_validation": False}},
    ]
    events_path, runs_dir, _ = _build_campaign(tmp_path / "sr", specs)

    proc = _run_cli(
        [
            "--events", str(events_path),
            "--runs", str(runs_dir),
            "--name", "incomplete",
            "--dx-hr", "4",
            "--scale", "4",
            "--crs", "EPSG:32140",
        ]
    )
    assert proc.returncode != 0
    for bad_id in (
        "ev_fine_pending",
        "ev_coarse_missing_entry",
        "ev_no_map_nc",
        "ev_no_out_dir",
        "ev_val_false",
        "ev_val_missing_ok",
        "ev_val_missing_file",
    ):
        assert bad_id in proc.stderr
    assert "ev_good" not in proc.stderr


def test_allow_missing_skips_and_lists_incomplete_events(tmp_path):
    specs = [
        {"id": "ev_good_train", "split": "train"},
        {"id": "ev_good_val", "split": "val"},
        {"id": "ev_not_done", "split": "train", "fine": {"status": "running"}},
        {"id": "ev_bad_val", "split": "test", "coarse": {"validation_data": {"ok": False}}},
    ]
    events_path, runs_dir, _ = _build_campaign(tmp_path / "sr", specs)
    out_path = tmp_path / "pilot.yaml"

    proc = _run_cli(
        [
            "--events", str(events_path),
            "--runs", str(runs_dir),
            "--name", "pilot",
            "--dx-hr", "4",
            "--scale", "4",
            "--crs", "EPSG:32140",
            "--allow-missing",
            "--out", str(out_path),
        ]
    )
    assert proc.returncode == 0, proc.stderr
    assert "ev_not_done" in proc.stderr
    assert "ev_bad_val" in proc.stderr

    generated = yaml.safe_load(out_path.read_text(encoding="utf-8"))
    assert [(e["name"], e["split"]) for e in generated["events"]] == [
        ("ev_good_train", "train"),
        ("ev_good_val", "val"),
    ]


def test_allow_missing_fails_when_zero_events_remain(tmp_path):
    specs = [{"id": "ev_only", "split": "train", "fine": {"status": "failed"}}]
    events_path, runs_dir, _ = _build_campaign(tmp_path / "sr", specs)

    proc = _run_cli(
        [
            "--events", str(events_path),
            "--runs", str(runs_dir),
            "--name", "empty",
            "--dx-hr", "4",
            "--scale", "4",
            "--crs", "EPSG:32140",
            "--allow-missing",
        ]
    )
    assert proc.returncode != 0
    assert "ev_only" in proc.stderr


def test_generated_yaml_loads_and_prepares_from_arbitrary_cwd(tmp_path, monkeypatch):
    specs = [
        {"id": "storm_train", "split": "train"},
        {"id": "storm_val", "split": "val"},
        {"id": "storm_test", "split": "test"},
    ]
    events_path, runs_dir, _ = _build_campaign(tmp_path / "sr", specs, real_ugrid=True)

    cfg_dir = tmp_path / "cfg"
    (cfg_dir / "data").mkdir(parents=True)
    shutil.copy(CONFIG_DIR / "base.yaml", cfg_dir / "base.yaml")
    out_path = cfg_dir / "data" / "houston_sub1.yaml"

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    proc = _run_cli(
        [
            "--events", str(events_path),
            "--runs", str(runs_dir),
            "--name", "houston_sub1",
            "--dx-hr", "1",
            "--scale", "4",
            "--crs", "EPSG:32140",
            "--out", str(out_path),
        ],
        cwd=elsewhere,
    )
    assert proc.returncode == 0, proc.stderr

    monkeypatch.chdir(elsewhere)
    cfg = load_config(
        ["data=houston_sub1", f"paths.prepared_dir={tmp_path / 'prepared'}"],
        config_dir=cfg_dir,
    )
    manifest_path = prepare(cfg)
    manifest = Manifest.load(manifest_path)

    assert manifest.source == "grid"
    assert manifest.scale == 4
    assert manifest.variables == ["depth"]
    assert {split: [e["event"] for e in entries] for split, entries in manifest.splits.items()} == {
        "train": ["storm_train"],
        "val": ["storm_val"],
        "test": ["storm_test"],
    }


def test_rejects_split_counts_mismatch_and_unsafe_event_ids(tmp_path):
    events_path, runs_dir, _ = _build_campaign(
        tmp_path / "sr_counts",
        [{"id": "ev_a", "split": "train"}],
        split_counts={"train": 2},
    )
    proc = _run_cli(
        [
            "--events", str(events_path),
            "--runs", str(runs_dir),
            "--name", "bad_counts",
            "--dx-hr", "4",
            "--scale", "4",
            "--crs", "EPSG:32140",
        ]
    )
    assert proc.returncode != 0
    assert "split_counts" in proc.stderr

    events_path2, runs_dir2, _ = _build_campaign(
        tmp_path / "sr_dup",
        [{"id": "ev_dup", "split": "train"}, {"id": "ev_dup", "split": "train"}],
    )
    proc2 = _run_cli(
        [
            "--events", str(events_path2),
            "--runs", str(runs_dir2),
            "--name", "dup",
            "--dx-hr", "4",
            "--scale", "4",
            "--crs", "EPSG:32140",
        ]
    )
    assert proc2.returncode != 0
    assert "ev_dup" in proc2.stderr


def test_rejects_non_bool_ok_and_corrupt_validation_json(tmp_path):
    specs = [
        {"id": "ev_str_ok", "split": "train", "fine": {"validation_data": {"ok": "true"}}},
        {"id": "ev_bad_json", "split": "val", "coarse": {"validation_data": "{not json"}},
    ]
    events_path, runs_dir, _ = _build_campaign(tmp_path / "sr", specs)
    proc = _run_cli(
        [
            "--events", str(events_path),
            "--runs", str(runs_dir),
            "--name", "bad_val",
            "--dx-hr", "4",
            "--scale", "4",
            "--crs", "EPSG:32140",
        ]
    )
    assert proc.returncode != 0
    assert "ev_str_ok" in proc.stderr
    assert "ev_bad_json" in proc.stderr


@pytest.mark.parametrize(
    ("extra_args", "expected_text"),
    [
        (["--dx-hr", "0", "--scale", "4"], "dx_hr"),
        (["--dx-hr", "4", "--scale", "1"], "scale"),
        (["--dx-hr", "4", "--scale", "4", "--bbox", "10", "0", "10", "5"], "bbox"),
    ],
)
def test_rejects_invalid_grid_cli_arguments(tmp_path, extra_args, expected_text):
    events_path, runs_dir, _ = _build_campaign(tmp_path / "sr", [{"id": "ev_a", "split": "train"}])
    proc = _run_cli(
        [
            "--events", str(events_path),
            "--runs", str(runs_dir),
            "--name", "bad_cli",
            "--crs", "EPSG:32140",
            *extra_args,
        ]
    )
    assert proc.returncode != 0
    assert expected_text in proc.stderr


def test_output_is_reproducible_across_runs(tmp_path):
    specs = [{"id": "ev_1", "split": "train"}, {"id": "ev_2", "split": "val"}]
    events_path, runs_dir, _ = _build_campaign(tmp_path / "sr", specs)
    out1 = tmp_path / "run1.yaml"
    out2 = tmp_path / "run2.yaml"
    common = [
        "--events", str(events_path),
        "--runs", str(runs_dir),
        "--name", "houston_sub1",
        "--dx-hr", "4",
        "--scale", "4",
        "--crs", "EPSG:32140",
    ]
    assert _run_cli([*common, "--out", str(out1)]).returncode == 0
    assert _run_cli([*common, "--out", str(out2)]).returncode == 0
    assert out1.read_bytes() == out2.read_bytes()


def test_gitignore_ignores_top_level_data_dir_only(tmp_path):
    gitignore = FLOOD_SR_ROOT / ".gitignore"
    lines = [line.strip() for line in gitignore.read_text(encoding="utf-8").splitlines()]
    assert "/data/" in lines

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    shutil.copy(gitignore, repo / ".gitignore")

    ignored = subprocess.run(
        ["git", "check-ignore", "data/houston_sub1/manifest.yaml"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ignored.returncode == 0

    for tracked_path in ("configs/data/houston_sub1.yaml", "floodsr/data/new_module.py"):
        not_ignored = subprocess.run(
            ["git", "check-ignore", tracked_path],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )
        assert not_ignored.returncode == 1, f"{tracked_path} should not be ignored"
