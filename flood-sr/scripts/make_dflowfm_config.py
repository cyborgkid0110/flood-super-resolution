#!/usr/bin/env python3
import argparse
from collections import Counter
from collections.abc import Sequence
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import yaml

EXAMPLE_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "data" / "dflowfm_example.yaml"
TEMPLATE_KEYS = ("variables", "time", "patch_lr", "sampling", "normalize")
MESHES = ("fine", "coarse")


class ConfigGenError(ValueError):
    pass


def _is_safe_name(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and value not in (".", "..")
        and "/" not in value
        and "\\" not in value
    )


def _validate_params(
    name: str, dx_hr: float, scale: int, crs: str, bbox: Sequence[float] | None
) -> tuple[float, int, list[float] | None]:
    if not _is_safe_name(name):
        raise ConfigGenError(f"name must be a non-empty safe directory name, got {name!r}")
    if not math.isfinite(dx_hr) or dx_hr <= 0:
        raise ConfigGenError(f"dx_hr must be finite and positive, got {dx_hr!r}")
    if type(scale) is not int or scale < 2:
        raise ConfigGenError(f"scale must be an integer >= 2, got {scale!r}")
    if not isinstance(crs, str) or not crs.strip():
        raise ConfigGenError(f"crs must be a non-empty string, got {crs!r}")
    parsed_bbox: list[float] | None = None
    if bbox is not None:
        if len(bbox) != 4 or any(not math.isfinite(v) for v in bbox):
            raise ConfigGenError(f"bbox must have 4 finite numbers, got {bbox!r}")
        x0, y0, x1, y1 = (float(v) for v in bbox)
        if x0 >= x1 or y0 >= y1:
            raise ConfigGenError(f"bbox requires x0 < x1 and y0 < y1, got {bbox!r}")
        parsed_bbox = [x0, y0, x1, y1]
    return float(dx_hr), scale, parsed_bbox


def _load_template(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigGenError(f"example config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigGenError(f"example config must be a YAML mapping: {path}")
    missing = [key for key in TEMPLATE_KEYS if key not in data]
    if missing:
        raise ConfigGenError(f"example config {path} missing keys: {', '.join(missing)}")
    return {key: data[key] for key in TEMPLATE_KEYS}


def _load_catalog(events_path: Path) -> tuple[dict[str, int], list[dict[str, Any]], str]:
    path = events_path.expanduser().resolve()
    if not path.is_file():
        raise ConfigGenError(f"events catalog not found: {path}")
    raw_bytes = path.read_bytes()
    catalog_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        catalog = yaml.safe_load(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as err:
        raise ConfigGenError(f"failed to parse events catalog {path}: {err}") from err
    if not isinstance(catalog, dict):
        raise ConfigGenError(f"events catalog must be a YAML mapping: {path}")

    raw_counts = catalog.get("split_counts")
    if not isinstance(raw_counts, dict) or not raw_counts:
        raise ConfigGenError(f"{path}: split_counts must be a non-empty mapping")
    split_counts: dict[str, int] = {}
    for split_name, count in raw_counts.items():
        if not isinstance(split_name, str) or not split_name.strip():
            raise ConfigGenError(f"{path}: invalid split name in split_counts: {split_name!r}")
        if type(count) is not int or count < 0:
            raise ConfigGenError(f"{path}: split_counts[{split_name!r}] must be a non-negative int")
        split_counts[split_name] = count

    raw_events = catalog.get("events")
    if not isinstance(raw_events, list) or not raw_events:
        raise ConfigGenError(f"{path}: events must be a non-empty list")

    seen_ids: set[str] = set()
    duplicates: list[str] = []
    unknown_splits: list[str] = []
    actual_counts: Counter[str] = Counter()
    events: list[dict[str, Any]] = []
    for index, item in enumerate(raw_events):
        if not isinstance(item, dict):
            raise ConfigGenError(f"{path}: event[{index}] must be a mapping")
        event_id = item.get("id")
        if not _is_safe_name(event_id):
            raise ConfigGenError(f"{path}: event[{index}] has invalid id {event_id!r}")
        if event_id in seen_ids:
            duplicates.append(event_id)
        seen_ids.add(event_id)
        split = item.get("split")
        if not isinstance(split, str) or split not in split_counts:
            unknown_splits.append(f"{event_id}: {split!r}")
        else:
            actual_counts[split] += 1
        events.append(item)

    if duplicates:
        raise ConfigGenError(f"{path}: duplicate event ids: {', '.join(sorted(set(duplicates)))}")
    if unknown_splits:
        known = ", ".join(split_counts)
        raise ConfigGenError(
            f"{path}: unknown split names ({'; '.join(unknown_splits)}); expected one of: {known}"
        )

    observed = {name: actual_counts.get(name, 0) for name in split_counts}
    if observed != split_counts:
        raise ConfigGenError(
            f"{path}: split_counts mismatch: declared {split_counts}, actual {observed}"
        )
    return split_counts, events, catalog_sha


def _load_state(runs_root: Path, expected_sha: str) -> tuple[Path, dict[str, dict[str, Any]]]:
    root = runs_root.expanduser().resolve().parent
    state_path = root / "campaign_state.json"
    if not state_path.is_file():
        raise ConfigGenError(f"campaign state not found: {state_path}")
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ConfigGenError(f"failed to parse {state_path}: {err}") from err
    if not isinstance(state, dict):
        raise ConfigGenError(f"campaign state must be a JSON object: {state_path}")

    recorded_sha = state.get("catalog_sha256")
    if not isinstance(recorded_sha, str) or recorded_sha.lower() != expected_sha.lower():
        raise ConfigGenError(
            f"catalog_sha256 mismatch in {state_path}: "
            f"state has {recorded_sha!r}, events.yaml has {expected_sha!r}"
        )

    runs = state.get("runs")
    if not isinstance(runs, dict):
        raise ConfigGenError(f"{state_path}: runs must be a JSON object")
    by_mesh: dict[str, dict[str, Any]] = {}
    for mesh in MESHES:
        mesh_runs = runs.get(mesh, {})
        if not isinstance(mesh_runs, dict):
            raise ConfigGenError(f"{state_path}: runs.{mesh} must be a JSON object")
        by_mesh[mesh] = mesh_runs
    return root, by_mesh


def _check_mesh_run(root: Path, mesh: str, entry: Any) -> tuple[Path | None, list[str]]:
    if not isinstance(entry, dict):
        return None, [f"{mesh}: missing run entry"]

    reasons: list[str] = []
    status = entry.get("status")
    if status != "done":
        reasons.append(f"{mesh}: status={status!r} (expected 'done')")

    out_dir: Path | None = None
    raw_output = entry.get("output")
    if not isinstance(raw_output, str) or not raw_output.strip():
        reasons.append(f"{mesh}: missing output path")
    else:
        candidate = (root / raw_output).resolve()
        if not candidate.is_dir():
            reasons.append(f"{mesh}: output dir not found ({candidate})")
        elif not any(p.is_file() for p in candidate.glob("*_map.nc")):
            reasons.append(f"{mesh}: no *_map.nc in output dir ({candidate})")
        else:
            out_dir = candidate

    raw_validation = entry.get("validation")
    if not isinstance(raw_validation, str) or not raw_validation.strip():
        reasons.append(f"{mesh}: missing validation path")
    else:
        val_path = (root / raw_validation).resolve()
        if not val_path.is_file():
            reasons.append(f"{mesh}: validation file not found ({val_path})")
        else:
            try:
                val_data = json.loads(val_path.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                reasons.append(f"{mesh}: invalid validation JSON ({val_path})")
            else:
                if not isinstance(val_data, dict) or val_data.get("ok") is not True:
                    reasons.append(f"{mesh}: validation ok is not true ({val_path})")

    return (out_dir if not reasons else None), reasons


def build_config(
    events_path: Path,
    runs_root: Path,
    name: str,
    dx_hr: float,
    scale: int,
    crs: str,
    bbox: Sequence[float] | None = None,
    allow_missing: bool = False,
    template_path: Path = EXAMPLE_CONFIG,
) -> tuple[dict[str, Any], list[tuple[str, list[str]]]]:
    dx_hr_val, scale_val, bbox_val = _validate_params(name, dx_hr, scale, crs, bbox)
    template = _load_template(template_path)
    _, events, catalog_sha = _load_catalog(events_path)
    root, by_mesh = _load_state(runs_root, catalog_sha)

    kept: list[dict[str, str]] = []
    missing: list[tuple[str, list[str]]] = []
    for event in events:
        event_id = event["id"]
        fine_dir, fine_reasons = _check_mesh_run(root, "fine", by_mesh["fine"].get(event_id))
        coarse_dir, coarse_reasons = _check_mesh_run(root, "coarse", by_mesh["coarse"].get(event_id))
        reasons = [*fine_reasons, *coarse_reasons]
        if reasons or fine_dir is None or coarse_dir is None:
            missing.append((event_id, reasons))
            continue
        kept.append(
            {
                "name": event_id,
                "hr": str(fine_dir),
                "lr": str(coarse_dir),
                "split": event["split"],
            }
        )

    if missing and not allow_missing:
        details = "; ".join(f"{eid} ({', '.join(reasons)})" for eid, reasons in missing)
        raise ConfigGenError(f"{len(missing)} incomplete/unvalidated event(s): {details}")
    if not kept:
        details = "; ".join(f"{eid} ({', '.join(reasons)})" for eid, reasons in missing)
        raise ConfigGenError(f"no complete validated events remain: {details}")

    config = {
        "name": name,
        "source": "dflowfm",
        "variables": template["variables"],
        "dx_hr": dx_hr_val,
        "scale": scale_val,
        "dx_lr": None,
        "bbox": bbox_val,
        "crs": crs.strip(),
        "time": template["time"],
        "events": kept,
        "split": {"mode": "by_event"},
        "patch_lr": template["patch_lr"],
        "sampling": template["sampling"],
        "normalize": template["normalize"],
    }
    return config, missing


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a flood-sr D-Flow FM data config YAML.")
    parser.add_argument("--events", required=True, type=Path, help="Path to events.yaml")
    parser.add_argument("--runs", required=True, type=Path, help="Path to campaign runs root")
    parser.add_argument("--name", required=True, help="Dataset name")
    parser.add_argument("--dx-hr", required=True, type=float, help="High-resolution raster spacing")
    parser.add_argument("--scale", required=True, type=int, help="Integer HR/LR scale factor")
    parser.add_argument("--crs", required=True, help="Coordinate reference system (e.g. EPSG:32140)")
    parser.add_argument(
        "--bbox", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"), default=None,
        help="Optional bounding box x0 y0 x1 y1",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output YAML path (default: stdout)")
    parser.add_argument(
        "--allow-missing", action="store_true",
        help="Skip incomplete or unvalidated events and list them on stderr",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    ns = parse_args(argv)
    try:
        config, missing = build_config(
            events_path=ns.events,
            runs_root=ns.runs,
            name=ns.name,
            dx_hr=ns.dx_hr,
            scale=ns.scale,
            crs=ns.crs,
            bbox=ns.bbox,
            allow_missing=ns.allow_missing,
        )
    except ConfigGenError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    if missing:
        print(f"skipped {len(missing)} incomplete/unvalidated event(s):", file=sys.stderr)
        for eid, reasons in missing:
            print(f"  - {eid}: {', '.join(reasons)}", file=sys.stderr)

    rendered = yaml.safe_dump(config, sort_keys=False)
    if ns.out is not None:
        ns.out.parent.mkdir(parents=True, exist_ok=True)
        ns.out.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
