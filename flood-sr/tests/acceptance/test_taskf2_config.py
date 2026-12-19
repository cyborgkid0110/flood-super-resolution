from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

from floodsr.config import CONFIG_DIR, load_config


@pytest.fixture
def campaign(tmp_path):
    root = tmp_path / "hydraulics"
    events_file = root / "rain" / "events.yaml"
    events_file.parent.mkdir(parents=True)
    runs = root / "runs"
    runs.mkdir()
    caller = tmp_path / "training"
    caller.mkdir()
    generated = caller / "data" / "houston_sub1.yaml"
    shutil.copyfile(CONFIG_DIR / "base.yaml", caller / "base.yaml")

    splits = ["train"] * 24 + ["val"] * 9 + ["test"] * 6
    events = []
    state = {
        "version": 1,
        "template_sha256": {"coarse": "a" * 64, "fine": "b" * 64},
        "max_parallel": 1,
        "runs": {"coarse": {}, "fine": {}},
    }
    for index, split in enumerate(splits):
        synthetic = index >= 21
        source = "atlas14" if synthetic else ("mrms" if index % 2 else "stage4")
        event_id = f"{source}_{index:02}"
        events.append(
            {
                "id": event_id,
                "storm_id": f"storm_{index:02}",
                "start_utc": "2026-01-01T00:00:00Z",
                "end_utc": "2026-01-01T01:00:00Z",
                "duration_s": 3600,
                "hourly_mm": [50.0],
                "total_mm": 50.0,
                "peak_mm_h": 50.0,
                "intensity_class": "heavy",
                "source": source,
                "synthetic": synthetic,
                "return_period_y": 10 if synthetic else None,
                "fallback_reason": None,
                "split": split,
                "bc": f"rain/{event_id}.bc",
                "bc_sha256": sha256(event_id.encode()).hexdigest(),
                "provenance": f"rain/provenance/{event_id}.json",
            }
        )
        for mesh, records in state["runs"].items():
            run = runs / mesh / event_id
            output = run / "dflowfm" / "output"
            output.mkdir(parents=True)
            (output / "DFM_0000_map.nc").touch()
            validation = run / "validation.json"
            validation.write_text('{"ok": true, "errors": []}', encoding="utf-8")
            records[event_id] = {
                "status": "done",
                "attempt": 1,
                "fingerprint": sha256(f"{mesh}/{event_id}".encode()).hexdigest(),
                "output": output.relative_to(root).as_posix(),
                "validation": validation.relative_to(root).as_posix(),
                "error": None,
            }

    catalog = {
        "version": 1,
        "domain": "sub1",
        "crs": "EPSG:32140",
        "dt_s": 900,
        "seed": 42,
        "split_counts": {"train": 24, "val": 9, "test": 6},
        "landuse_calibrated": False,
        "events": events[::2] + events[1::2],
    }

    def save():
        events_file.write_text(yaml.safe_dump(catalog, sort_keys=False), encoding="utf-8")
        state["catalog_sha256"] = sha256(events_file.read_bytes()).hexdigest()
        (root / "campaign_state.json").write_text(json.dumps(state), encoding="utf-8")

    def generate(*extra):
        return subprocess.run(
            [
                sys.executable, str(CONFIG_DIR.parent / "scripts" / "make_dflowfm_config.py"),
                "--events", "../hydraulics/rain/events.yaml", "--runs", "../hydraulics/runs",
                "--name", "houston_sub1", "--dx-hr", "4", "--scale", "4", "--crs", "EPSG:32140",
                "--out", "data/houston_sub1.yaml", *extra,
            ],
            cwd=caller,
            capture_output=True,
            text=True,
        )

    save()
    return root, events_file, generated, catalog, state, save, generate


@pytest.mark.parametrize("custom_splits", [False, True])
def test_loads_catalog_splits_and_resolves_paths_from_campaign_root(campaign, custom_splits):
    root, _, generated, catalog, state, save, generate = campaign
    if custom_splits:
        candidate = next(event for event in catalog["events"] if event["split"] == "test")
        candidate["split"] = "holdout"
        catalog["split_counts"]["test"] -= 1
        catalog["split_counts"]["holdout"] = 1
        save()

    result = generate()
    assert result.returncode == 0, result.stderr
    config = load_config(["data=houston_sub1"], config_dir=generated.parent.parent).data
    assert (config.source, config.scale, config.dx_hr, config.crs) == ("dflowfm", 4, 4, "EPSG:32140")
    assert config.variables.depth == "mesh2d_waterdepth"
    assert config.split.mode == "by_event"
    assert Counter(event.split for event in config.events) == catalog["split_counts"]
    assert [(event.name, event.split) for event in config.events] == [
        (event["id"], event["split"]) for event in catalog["events"]
    ]
    for event in config.events:
        for side, mesh in (("hr", "fine"), ("lr", "coarse")):
            assert Path(event[side]) == root / state["runs"][mesh][event.name]["output"]


def test_refuses_byte_change_to_catalog_even_if_yaml_is_equivalent(campaign):
    _, events_file, generated, _, _, _, generate = campaign
    result = generate()
    assert result.returncode == 0, result.stderr
    previous = generated.read_bytes()
    with events_file.open("ab") as stream:
        stream.write(b"\n# Byte-level catalog change\n")

    result = generate("--allow-missing")
    assert result.returncode == 2
    assert "catalog_sha256 mismatch" in result.stderr
    assert generated.read_bytes() == previous


@pytest.mark.parametrize("defect", ["unknown", "count"])
def test_refuses_inconsistent_catalog_splits(campaign, defect):
    _, _, generated, catalog, _, save, generate = campaign
    if defect == "unknown":
        catalog["events"][0]["split"] = "undeclared"
        expected = "unknown split"
    else:
        catalog["split_counts"]["val"] -= 1
        expected = "split_counts mismatch"
    save()

    result = generate("--allow-missing")
    assert result.returncode == 2
    assert expected in result.stderr
    assert not generated.exists()


def test_allow_missing_skips_only_incomplete_or_unvalidated_pairs(campaign):
    root, _, generated, catalog, state, save, generate = campaign
    missing, failed, false_ok, missing_ok, no_map = [item["id"] for item in catalog["events"][:5]]
    del state["runs"]["fine"][missing]
    state["runs"]["coarse"][failed]["status"] = "failed"
    for event, document in ((false_ok, '{"ok": false}'), (missing_ok, '{"valid": true}')):
        path = root / state["runs"]["fine"][event]["validation"]
        path.write_text(document, encoding="utf-8")
    path = root / state["runs"]["coarse"][no_map]["output"] / "DFM_0000_map.nc"
    path.unlink()
    save()
    excluded = {missing, failed, false_ok, missing_ok, no_map}

    strict = generate()
    assert strict.returncode == 2
    assert not generated.exists()
    partial = generate("--allow-missing")
    assert partial.returncode == 0, partial.stderr
    for result in (strict, partial):
        assert all(event in result.stderr for event in excluded)
        for reason in ("missing run entry", "status='failed'", "validation ok", "no *_map.nc"):
            assert reason in result.stderr
    config = load_config(["data=houston_sub1"], config_dir=generated.parent.parent).data
    assert [(item.name, item.split) for item in config.events] == [
        (event["id"], event["split"]) for event in catalog["events"] if event["id"] not in excluded
    ]
