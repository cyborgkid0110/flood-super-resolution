# Tester B Notes (flood-sr)

## Goal & Environment
- Modular PyTorch flood-depth SR (Choi et al. 2025: ResUNet, EDSR, RCAN) for PNG pairs and D-Flow FM `.nc` (single or MPI-partitioned), any integer scale.
- WSL venv `~/.venvs/flood-sr` verified: CUDA `True` (RTX 500 Ada 4 GB), numpy 2.5.5, torch 2.11.0+cu128, `numba-celltree` installed (`pyproj` not installed).
- Rule: never edit dev files, never install packages, never git commit.

## Architecture & Hard Rules
- Flow: `prepare` -> `manifest.yaml` (+ north-up `grid.nc`) -> `SRDataset` -> `SRModel` -> `engine`.
- Grid: `y` descending (north-up), `x` ascending, cell centres, float32, `NaN` = outside domain (not dry 0).
- Deps: `models/*` no `io`/`data`; `io/*` no `torch`; `engine/*` via Dataset/SRModel/config only.
- Style: minimal 1-line English comments (no multi-line docstrings); YAML via OmegaConf; hparams `filters`/`depth`/`n_resblocks`/`n_groups`/`n_rcab`.

## Verified Interfaces
- Task 0 (baseline): `config.load_config`, `registry`, `errors`, `configs/base.yaml`. (6/6)
- Task 3 (APPROVED, `fsr-t3-metrics`): `masked_l1`, `metrics`, `Normalizer`. (dev 24/24, acc 19/19)
- Task 4 (APPROVED, `fsr-t4-dflowfm`): `find_map_files`, `open_map` (now supports `variables=`), `common_times`, `select_time_indices`, `mesh_bounds`, `median_face_size`, `aligned_grids`, `face_index_map`, `rasterize`. (dev 113/113, acc 17/17; Houston 16-part NaN-hole proof complete)
- Task 7 (APPROVED, `fsr-t7-prep`): `prepare_dflowfm` (`@register_preparer("dflowfm")`), `configs/data/dflowfm_example.yaml`. (dev 329/329, acc 5/5)
  - Verified: topology-only partition merge + per-timestep streaming (10-step 722.2 MB vs 60-step 723.8 MB RSS), `lr.spec.refine(s)==hr.spec`, common times, HR single + LR partitioned, bbox & bounds intersection, `drop_initial_dry`, `time.stride`/`range`, `depth_scale: auto` 99.9th train pct as plain YAML float, `by_event`/`by_time`/`random` splits, `dx`/`scale` conflict errors, negative-depth clamping + warnings, idempotency, end-to-end `build_dataset` alignment.
  - Houston smoke (`/tmp/floodsr-prep-qa-dfm`, dx_hr=4, x2, 4 steps): 9.01s, 1191.9 MB RSS, 407,418 valid 2x2 blocks MAE 0.0095-0.0115 m / corr 0.909-0.941; loads in `build_dataset`.

## Pending Tasks
- Task 8 (trainer/evaluator/inference), Task 9 (CLI/README/GPU E2E). (Tasks 1, 2, 5, 6 already merged into `flood-sr-pytorch`.)

## Known Risks & Testing Notes
- Minor polish (Task 7): without `pyproj`, `xugrid` returns `CrsPlaceholder`, so `str(crs)` writes `"CrsPlaceholder({...})"` into `grid.nc` `crs` attr instead of `EPSG:32140`.
- Run cross-worktree acceptance tests with `pytest --noconftest` and `PYTHONPATH=<dev>/flood-sr`.
- Depth classes: `< 0.15` non-flood, `0.15-0.30` mild, `> 0.30` severe; CSI threshold 0.15 m.

## Round History
- Round 0 (setup): Baseline 6/6, CUDA True, `helpers.py` + `test_helpers.py` (15/15).
- Round 1 (Task 3, APPROVE): `test_task3_metrics.py` 19/19, dev 24/24.
- Round 2 (Task 4, APPROVE): `test_task4_dflowfm.py` 17/17, dev 113/113.
- Round 3 (Task 7, APPROVE): `test_task7_prepare_dflowfm.py` 5/5, dev 329/329, Houston E2E + flat RSS verified.
