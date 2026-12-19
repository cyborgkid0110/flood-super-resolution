# Houston sub1 hydraulic dataset implementation plan

**Goal.** Produce 39 matched coarse and fine D-Flow FM events for White Oak Bayou sub1 on `homeserver`. Hand off depth maps, event splits and provenance to [the SR plan, task F2](2026-12-19-houston-sub1-flood-sr-cicd.md).

**Scope.** Stages 1–7 of the [production design](../specs/2026-12-19-houston-sub1-dataset-production-design.md). The design review found a daily archive labelled hourly, a model dependency in the infiltration test and a clock mismatch for afternoon storms.

**Status, 2026-12-19.** Hydraulic code integrated through `sr-dataset` at `971dfdc`. Gates 2–6 passed. Stage 7 started at 13:17Z with `--jobs 2` and `cpu_sets` 0–19 and 20–39, coarse first, then fine. The checklist below describes the procedure. Campaign verification and release remain pending.

## Deviations / decisions log — 2026-12-19

- **Gates 2–3.** DAMO passed. The first coarse mesh reached only 3.0×. The user kept the 4× target. T6b added `--free-roads --scale-geometry` on coarse only. The accepted pair has 96,337 coarse and 676,456 fine cells. The ratio of median cell sizes (square root of area, coarse/fine) is 3.661 and the face count ratio (fine/coarse) is 7.02.
- **Gate 4 (T10b).** Match pulse map faces to the published mesh by vertex cycles, allowing cyclic shifts and reversed winding. Infiltration relative error was 9.6e-4.
- **Gate 5 (T16a).** The kernel writes `crossdeffile` twice. Rank MDU normalization drops identical duplicates. Validation rejects conflicting values. Uniform 50 mm/h pilots over 3 h took 362 s on coarse (5.66 GB peak) and 4,613 s on fine (12.5 GB peak). Both recommended two parallel jobs.
- **T11b/T12b.** IEM Stage IV was too slow for the full catalogue. Merge each hour using AWS S3 MRMS MultiSensor QPE 01H Pass2 first and hourly Stage IV only as fallback. PFDS moved to `/cgi-bin/new/`. The host lacks NOAA’s intermediate certificate, so task 17 imports a PFDS export.
- **T12c.** Six years of MRMS yielded 359 eligible storms ≤3 h before intensity screening. Only 21 qualified as heavy (16) or extreme (5). Another 106 heavy or extreme storms exceeded 3 h. The user chose `rain.min_class: heavy` and all 18 Atlas 14 designs. Record `below_min_class` at selection and `below_min_class_after_resolve` if the resolved peak drops below the threshold. Both resolve and publish refuse stale selections after screening changes.
- **Gate 6.** Published and verified `events.yaml` (SHA-256 prefix `11da71a3`) with 39 events, below the original ceiling of 50. The 24/9/6 split puts 18 synthetic and six observed heavy events in train, leaving it with no observed extreme storm. Validation (9) and test (6) contain observed storms only.

## Global Constraints

- Dev tasks run in local worktrees based on `delft3d_dhydamo:sr-dataset`. Use separate topic branches for concurrent worktrees. The orchestrator integrates reviewed changes on `sr-dataset`. Only track code, configuration, tests and documentation. Comments are minimal, single-line English.
- From the hydraulic repo root, use Python 3.12 in `hydrolib_env`. For each dev task write the named tests first, run `python -m pytest -q tests/sr/<test_file>` to see the intended failure, implement, rerun and run `python -m pytest -q tests/sr`. Use temporary small fixtures, mocked network and fake processes. No local solver, Docker, production data or internet required for pytest. A tester independently repeats the cases before integration.
- Ops tasks use only `ssh -o BatchMode=yes homeserver`. No sudo or SSH configuration access. Fast-forward the clean tracked branch to reviewed commits between stages, preserving untracked host files. Freeze code, engine, templates and catalogue during active runs. Keep all production inputs, logs and outputs under the dataset. No data in CI or commits.
- Paths below are relative to the hydraulic repo unless marked otherwise. Set shell variables from CLI or the operator environment. `D` is the absolute path to `houston/houston_white_oak_bayou`, `R=$D/sr`, `C=$R/config.yaml`, `O=$D/output`, `S=$D/submodels/sub1`, `PY` is the environment Python, `M` is `coarse` or `fine`. `T` abbreviates `tool/scripts`, `Q` abbreviates `tests/sr`. In commands below `sr <module> ...` means `"$PY" -u -m tool.scripts.<module> --config "$C" ...`. Provide these values as arguments or YAML. Never embed an operator path in code.
- Detached jobs use a real executable, for example the command below from the repo root on the host. Give each attempt a fresh log and record PID, exit code, start/end UTC, input hashes and a validated completion record. Use the same pattern for every **long job** below. Reconnect to inspect state and logs. Loss of an SSH connection must leave the job running.

```bash
mkdir -p "$R/logs"
job="campaign-$(date -u +%Y%m%dT%H%M%SZ)"
nohup "$PY" -u -m tool.scripts.sr_campaign --config "$C" run --mesh coarse --resume --jobs 2 \
  </dev/null >"$R/logs/$job.log" 2>&1 &
echo "$!" >"$R/logs/$job.pid"
```

- Run stages in order on the host. A dev task's host gate is checked at the indicated ops task. Run coarse before fine. Isolate the stage 4 diagnostic and stage 5 benchmark from the stage 6 catalogue. These technical trials never enter a split. Real campaign runs start after the stage 6 gate.
- Defaults fixed by the design are EPSG:32140, target-size multipliers 1 and 4, raster spacings 4 and 16 m, 20 MPI ranks, 900 s forcing/output and maximum internal step, dry start, no post-rain tail, at most 10,800 s. Persist uncalibrated land-use estimates, hourly rain limitations and artificial cut boundaries in the handoff.

## File map

| Repo path | Task | Change |
|---|---|---|
| `houston/{preprocessing.md,setup_boundary_conditions.py}`, `T/{build_wob_submodel_model.py,fix_culvert_inverts.py}` | 1 | Preserve baseline changes |
| `.gitignore`, `houston/sr_sub1.example.yaml`, `T/sr_common.py`, `Q/{conftest.py,test_common.py}` | 2 | Configuration, fixtures and safe publication |
| `T/sr_damo.py`, `Q/test_damo.py` | 4 | Conversion, postprocessing and split |
| `houston/build_triangular_mesh.py`, `T/sr_mesh.py`, `Q/test_mesh.py` | 6 | Target scaling and geometric checks |
| `houston/landuse_params.yaml`, `T/landuse_fields.py`, `Q/test_fields.py` | 8 | Land use, XYZ and parameter blocks |
| `T/sr_engine.py`, `T/partition_wob_submodel.py`, `Q/test_engine.py` | 9 | Docker execution and partitioning |
| `T/sr_template.py`, `Q/test_template.py` | 10 | Model staging, output controls and pulse test |
| `T/sr_precip.py`, `Q/test_precip.py` | 11 | Hourly data acquisition and area means |
| `T/sr_events.py`, `Q/test_events.py` | 12 | Storm selection, forcing, splits and catalogue |
| `T/sr_run.py`, `Q/test_run.py` | 13 | Per-run staging and validation |
| `T/sr_campaign.py`, `Q/test_campaign.py` | 14 | Scheduler, watchdog and restart |

Ops tasks create the generated files listed in their sections. The hydraulic tasks need no edits in HyDAMOAdapter, Delft3D or flood-sr.

## Execution waves

1. Orchestrator task 1, then dev task 2. Stage 1 ops task 3.
2. Dev tasks 4, 6, 8, 9 and 11 in parallel after 2. Run stage 2 ops task 5 after 3 and 4, then stage 3 ops task 7 after 5 and 6. Code work may overlap host jobs.
3. Dev task 10 after 8 and 9, task 12 after 11, task 13 after 9 and the event contract below, then task 14 after 13. Task 10 and the rain pipeline can proceed independently.
4. Stage 4 ops task 15 after 7, 8, 9 and 10. Stage 5 ops task 16 after 14 and 15. Stage 6 ops task 17 after 12 and 16. Stage 7 ops task 18 after 17. F2 implements the schema below.

## Handoff contract for F2

`R/rain/events.yaml` is UTF-8 YAML with quoted UTC timestamps. Each ID is safe as a single directory name. Example values illustrate the format only.

```yaml
version: 1
domain: sub1
crs: EPSG:32140
dt_s: 900
seed: 42
split_counts: {train: 24, val: 9, test: 6}
landuse_calibrated: false
events:
  - id: obs_20260308T1800Z
    storm_id: storm_20260308T1800Z
    start_utc: "2026-03-08T18:00:00Z"
    end_utc: "2026-03-08T20:00:00Z"
    duration_s: 7200
    hourly_mm: [24.0, 10.0]
    total_mm: 34.0
    peak_mm_h: 24.0
    intensity_class: heavy
    source: mrms
    synthetic: false
    return_period_y: null
    fallback_reason: null
    split: train
    bc: rain/obs_20260308T1800Z.bc
    bc_sha256: "<hex>"
    provenance: rain/provenance/obs_20260308T1800Z.json
```

`R/campaign_state.json` is a single-writer JSON object. F2 resolves it at `Path(runs).parent / "campaign_state.json"`. All artifact paths are relative to `R`. Store one entry for each mesh and event. Example excerpt for one entry follows.

```json
{
  "version": 1,
  "catalog_sha256": "<hex>",
  "template_sha256": {"coarse": "<hex>", "fine": "<hex>"},
  "max_parallel": 2,
  "runs": {
    "coarse": {
      "obs_20260308T1800Z": {
        "status": "done", "attempt": 1, "fingerprint": "<hex>",
        "container": "sr-coarse-obs_20260308T1800Z-1",
        "started_utc": "2026-12-20T10:00:00Z", "ended_utc": "2026-12-20T11:00:00Z",
        "last_progress_utc": "2026-12-20T10:59:59Z", "model_time_s": 7200,
        "exit_code": 0, "peak_bytes": 9800000000, "wall_s": 3600,
        "log": "runs/coarse/obs_20260308T1800Z/attempt-1.log",
        "output": "runs/coarse/obs_20260308T1800Z/dflowfm/output",
        "validation": "runs/coarse/obs_20260308T1800Z/validation.json",
        "error": null
      }
    },
    "fine": {}
  }
}
```

Status is `pending|running|done|failed`, with null for unavailable metrics. F2 maps `id → name`, `fine.output → hr`, `coarse.output → lr`, preserving `split`. Require both entries done, matching hashes and validated outputs. Never infer a split from folder order. The pilot used for F4 should include a train event and a val event before training with validation. Automatic depth normalization needs train data (`floodsr/data/prepare_dflowfm.py:231–234,292–294`).

---

### Task 1 — Preserve and publish the local baseline

**Owner** Orchestrator, local integration on `sr-dataset`, then host ops. Sequential.

- [ ] Inspect `git status --short` and `git diff`. Commit only `houston/preprocessing.md`, `houston/setup_boundary_conditions.py`, `tool/scripts/build_wob_submodel_model.py`, `tool/scripts/fix_culvert_inverts.py` on `sr-dataset` and push if outstanding. At review time `git show --stat a2df1d8` already listed exactly those four files and both checkouts were at that commit. Treat that as completed on rerun.
- [ ] Verify commit ancestry, the four paths, and the absence of tracked dataset files on both sides. Use a fast-forward only. Never clean or reset the host working tree. Preserve the host-only `houston/SIMULATION_FIXES*.md`.

### Task 2 — Configuration and restart primitives

**Owner** Dev, local. **Files** Create `houston/sr_sub1.example.yaml`, `T/sr_common.py`, `Q/conftest.py`, `Q/test_common.py`. Modify `.gitignore`.

- [ ] Test first with a temporary dataset, unsafe IDs, missing paths, an interrupted JSON write, changed upstream content and two simultaneous lock requests. Test a second identical execution without changing output mtimes.
- [ ] Implement `load_config(path: Path) -> dict`, `fingerprint(inputs: list[Path], options: dict) -> str`, `atomic_json(path: Path, data: dict) -> None`, `valid_stage(root: Path, key: str) -> bool` and `stage_lock(path: Path)` as a process lock. Resolve paths relative to config, expand the home directory and reject output escapes. Use same-filesystem staging, atomic replacement and a validated `_SUCCESS.json` with input fingerprint, tool versions, output checksums and gate results. Match hashes before skipping. Preserve previous complete products on error. Never append to a partial conversion.
- [ ] Example keys include `dataset, adapter_root, delft_root, engine_bin, image, dem_dir, roi_layer, ranks, seed, scale, dt_s, params, cpu_sets, reserve_bytes, jobs, watchdog, rain`. Include launch timeouts, poll intervals, retry limits, source URLs, rate limits, coverage thresholds, dates and synthetic settings. Ignore `/houston/houston_white_oak_bayou/` and `/houston/raw/precip/`. Host gate in task 3.

### Task 3 — Prove the environment (stage 1)

**Owner** Ops, host. **Files** `R/config.yaml`, `R/checks/setup.json`, `R/checks/sequential/`, `O/{build.json,source.yaml}`.

- [ ] Set parameters from the example. Verify `git check-ignore "$R/campaign_state.json"` from the repo, available disk/RAM, the pinned Docker image ID, engine binaries and dependency imports. `triangle` reported 20250106 on the host. Install into `hydrolib_env` only if absent. Compare restored metadata against the two local v5 cleaned output files. Both are already present. Override the Windows DIMR path in staged inputs only.
- [ ] Copy `Delft3D/examples/dflowfm/01_dflowfm_sequential` inputs to a fresh check directory excluding old outputs and caches. Mount engine read-only and check directory writable. Follow `houston/SIMULATION_FIXES.md:171–185`, running `run_dimr.sh -c 1 -m dimr_config.xml` inside the container.
- [ ] **Gate 1.** Require a fresh successful `f34.dia` completion and readable `f34_map.nc`, recorded image and engine versions, and matching metadata. The original example already contains results.

### Task 4 — Reproducible adapter and sub1 extraction

**Owner** Dev, local. **Files** Create `T/sr_damo.py`, `Q/test_damo.py`. Parallel with 6, 8, 9 and 11.

- [ ] Test rule redirection without altering the source YAML, missing DEM tiles, intentional skips versus missing active output, postprocessing order, a failed conversion followed by retry, and split with two overlapping mock ROIs. Assert only sub1 is promoted.
- [ ] Implement `render_rules(source: Path, dem_dir: Path, target: Path) -> Path`, `verify_rules(results: list, rules: dict) -> None`, `check_sub1(path: Path) -> dict`. CLI `sr sr_damo build|verify`. Create a private staging root under `R/work/damo/<key>/`. Link the six input packages, OSM roads, region sidecars, `mesh_boundaries.gpkg:faces` and `wob_regions.gpkg` required by the original rules and split. Stage `rules.prod.yaml` beside them, preserving `source_root: .`, `region: region.shp` and a fresh relative `target_root: output`. Link the DEM directory inside the stage. Match `USGS_1M_15_x2[4-7]y33[0-2]_*.tif` (12 tiles). Run `python -m src run <absolute rules.prod.yaml>` from the adapter repo. Verify emitted layers, tables and rasters, including empty placeholders. Allow intended context/drop skips (`src/engine.py:20,60–85`).
- [ ] Copy restored metadata to the generated output. Run `T/reproject_dem.py <output>/rasters/dem.tif` to create `dem_32140.tif`. Preserve the original EPSG:26915 file. Execute `houston/preprocessing.md:107–113` on the staged output, including culvert repair and final pipe reset. Run `T/split_wob_submodels.py --data <stage>` with all ROIs for ownership. It has no ROI flag. Process only sub1 per lines 138–142, with topology-based boundary setup last. Preserve original region ownership and publish only output, sub1 and its manifest. No manual sub2–5 edits needed. Host gate in task 5.

### Task 5 — Generate DAMO and verify boundary assumptions (stage 2)

**Owner** Ops, host. **Files** `O/`, `S/`, `D/submodels/manifest.json`, `R/checks/damo.json`, `R/logs/damo-*.log`.

- [ ] **Long job, allow hours.** Launch `sr sr_damo build` detached. Inspect warnings and run `sr sr_damo verify`. A second build must reuse validated products.
- [x] **Gate 2.** Require every active rule to emit its targets, valid CRS and elevation ranges, all required layers from `source.yaml`, unique branch IDs and matching profiles. Compare final sub1 with the local snapshot of 3,561 hydroobjects, 3,430 culverts and 11 boundaries. Explain changes before using them. Local SQLite grouping found seven discharges totalling 20.763 m³/s and four level boundaries. Capture the generated split, inflow and stage values. Report upstream baseflow, downstream free outlets and closed cut pipes as assumptions.

### Task 6 — Mesh generation and quality checks

**Owner** Dev, local. **Files** Modify `houston/build_triangular_mesh.py`. Create `T/sr_mesh.py`, `Q/test_mesh.py`.

- [ ] Test first on a synthetic road, block, channel and outer band. Assert factor 1 preserves existing targets, 4 scales all non-channel lengths once and triangle area limits by 16, and invalid factors fail. Test missing land, inverted cells, mixed triangle/quad connectivity, fill indices, wrong ratio and one bad link.
- [ ] Thread `--size-scale FLOAT` (default 1) through classification and partitioning via `face_size(cls, zone, size_scale=1.0)`. Preserve channel exclusions, bank cap, snap and link-quality limits initially. Reject stale `--from-faces` inputs with incompatible scale. Write machine-readable QA including counts, coverage and link lengths. Existing checks at lines 799–807 merely warn.
- [ ] Implement `mesh_stats(net: Path, faces: Path) -> dict` and `compare_pair(fine: dict, coarse: dict) -> dict`. CLI `sr sr_mesh build --mesh coarse|fine` invokes the generator with `--data "$D" --roi wob_regions.gpkg:white_oak_sub1 --out-dir <stage> --size-scale <4|1>` plus `--free-roads --scale-geometry` for coarse only. `sr sr_mesh verify` checks both. Compute median square root of face polygon area in metres. Compare land coverage to the common ROI minus intended channel geometry. Gate in task 7.

### Task 7 — Produce and measure the mesh pair (stage 3)

**Owner** Ops, host. **Files** `R/mesh/{coarse,fine}/{mesh2d_net.nc,mesh_boundaries.gpkg,qa.json}`, `R/checks/mesh_pair.json`.

- [ ] Run task 6 commands for coarse, then fine, detached with separate logs. Verify the pair against the gate below.
- [x] **Gate 3.** Ratio 3.4–4.6, no inverted cells, non-manifold edges or edges without faces, max absolute orthogonality cosine ≤0.5, valid coverage and no unexplained holes. Preserve the intentional 1D channel cutouts (`build_triangular_mesh.py:17,397,771`). Local sub1 has 102 channel polygons covering 0.501 km². Check the spatial difference against the common mask and document simplification tolerances. If the ratio fails, inspect retained vertices and bank constraints, revise resampling and repeat. Keep target multipliers 1 and 4 and the independent raster ratio fixed.

### Task 8 — Spatial Manning and infiltration

**Owner** Dev, local. **Files** Create `houston/landuse_params.yaml`, `T/landuse_fields.py`, `Q/test_fields.py`.

- [ ] Test first with overlapping parcels, null labels, road-only and open fallback points, unknown groups, edge points, a rotated ordering and invalid capacities. Check mm/h → mm/day conversion, zero impervious infiltration, idempotent INI edits and preservation of 1D quantities.
- [ ] Port `calibration/tools/build_openda_case.py:74–86,197–219,466–481` from the local v5 cleaned dataset. Implement `classify(xy, parcels, roads, params) -> (classes, origins)`, `write_fields(net: Path, params: dict, dest: Path) -> dict` and `attach_fields(fm_dir: Path, fields: Path) -> None`. CLI `sr landuse_fields generate --mesh M` and `sr landuse_fields attach --mesh M --model <model-root>`. Use the sub1 land-use layer traced to `LandbaseAndRoads.gpkg:parcels_landuse` and buffered `OSM_Roads.gpkg:roads`. Assign one containing parcel by deterministic ID tie-break, then road, then open. Report unknown named classes instead of silently mapping them.
- [ ] Store class groups, road widths, `calibrated: false`, Manning n of 0.016/0.08/0.05/0.05 for road/residential/commercial/open. Proposed uncalibrated defaults where unspecified are 2.5 mm/h on pervious HSG D (bounded to 1–4) and pervious fractions 0/0.40/0.15/0.90 respectively. Keep them editable and persist the exact table. Compute effective capacity as pervious rate × fraction. Write headerless space-separated `x y value` in projected metres at full precision, once per final face.
- [ ] Add two `[Parameter]` blocks in `dflowfm/fieldFile.ini` for `frictioncoefficient` and `InfiltrationCapacity`. Set `dataFileType=sample`, `interpolationMethod=triangulation`, `locationType=2d`, `operand=O` and explicit files. Check interpolation at boundary links. Set `[physics] UnifFrictType=1`, `[grw] GroundWater=0`, `InfiltrationModel=2`, `UnifInfiltrationCapacity=0`. Spatial capacity XYZ uses mm/day, the uniform MDU key uses m/s. See kernel `dflowfm_data/unstruc_inifields.f90:1149–1151,1487–1496,1562–1565`. Check face coordinates against the builder's DEM-filtered net and regenerate on mismatch. Gate in task 15.

### Task 9 — Containerized engine and one partition per resolution

**Owner** Dev, local. **Files** Create `T/sr_engine.py`, `Q/test_engine.py`. Modify `T/partition_wob_submodel.py`.

- [ ] Test first with fake binaries, subprocess arguments, paths containing spaces, nonzero exit, a missing network, repeated rank reference, pure 2D rank, spurious extra rank, disjoint CPU lists and XML rank mismatch. Verify no native invocation in Docker mode and unchanged legacy CLI behavior.
- [ ] Provide `docker_argv(cfg, model, action, name, cpus, *, partition_args=()) -> list[str]` and `verify_partition(model: Path, ranks: int) -> dict`. Add `--docker-config <C>` to the partition wrapper. Invoke `partition_wob_submodel.py <model-root> --ndomains 20 --icgsolver 6 --seed <seed> --docker-config "$C"` in a fresh stage. Redirect its existing direct subprocess (lines 269–286) into Docker while preserving METIS retries and integrity checks. Avoid `genpolygon`. Never call the stale-file cleanup on a published template.
- [ ] Use the image recorded in task 3, user UID:GID, unlimited stack, `--init --shm-size=16g`, `OMP_NUM_THREADS=1`, `I_MPI_FABRICS=shm`, read-only engine mount, and a private writable working directory. Run `run_dflowfm.sh --partition:ndomains=20:contiguous=1:method=1:icgsolver=6:seed=<seed> DFM.mdu` from `dflowfm/`. Run simulations via `bash -lc` with `run_dimr.sh -c 20 -m dimr_config_parallel.xml` from model root. Mount static files under paths visible from inside the container. Use explicit named containers, preserve exit evidence before cleanup. Gate in task 16.

### Task 10 — Assemble templates and isolate the water-balance test

**Owner** Dev, local. **Files** Create `T/sr_template.py`, `Q/test_template.py`. Depends on 8 and 9.

- [ ] Test first with miniature MDU/INI/EXT/XML files, mismatched mesh coordinates and synthetic depth arrays. Assert one copy of each key, preserved thresholds and boundaries, 20 partition checks, no mutable link to a template, and rejection of a 24× capacity error.
- [ ] Implement `configure_depth_output(mdu: Path) -> None`, `pulse_check(area_m2, capacity_mm_h, depth_start, depth_end, rain_mm, seconds) -> dict`. CLI `sr sr_template pulse`, `sr sr_template build|verify --mesh M`. Build from private `R/work/model/M/` with sub1 DAMO inputs and selected `mesh2d_net.nc`. Run `T/build_wob_submodel_model.py <stage> --dem "$O/rasters/dem_32140.tif" --duration-h 3 --dt-min 15 --rain-mm-h 50 --slotw1d 0.01`. Use the resulting `delft3d_model/` as template root. Check sampled beds, 1D inverts, storage, cut outlets, links, no stale paths and dry initialization. Attach fields after the builder writes the INI. Verify before partitioning.
- [ ] Set `AutoTimestep=1, CFLMax=0.7, dtInit=1, dtUser=900, dtMax=900, TUnit=S`. Set `MapFormat=4, MapInterval=900, HisInterval=0, RstInterval=0, ClassMapInterval=0, Wrimap_every_dt=0, Wrimap_waterdepth=1`. Explicitly disable other map data switches including default s0/s1, velocity, flux, stress, roughness, viscosity, diffusion, rain, flow analysis and Numlimdt. Preserve rain physics, UGRID topology, domain ownership and time. Use a supported-key list from kernel `dflowfm_data/unstruc_model.f90:2025–2094`. Leave numeric thresholds alone. Validate actual output variables.
- [ ] Stage 4 uses the standalone coarse 2D mesh with a flat bed, closed perimeter, uniform shallow pre-wetting, no 1D exchange or evaporation and diagnostic-only forcing. Run a 900 s pulse of 1 mm plus a matched zero-capacity control. Measure `sum(area × (depth_end_control − depth_end_active))` against `sum(area × capacity_mm_h × 0.25 / 1000)` in m³ using actual active faces. Confirm applied rain from control storage, positive expected loss and no water limitation. Kernel `compute_hydrology/setgrwflowexpl.f90:82–90` caps uptake by available water. Use diagnostic station history at interior points of each class if needed. Keep these files separate from production. Gates in tasks 15 and 16.

### Task 11 — Hourly MRMS catalogue and Stage IV fallback

**Owner** Dev, local. **Files** Create `T/sr_precip.py`, `Q/test_precip.py`.

- [ ] Test first with small in-memory rasters and mocked HTTP. Cover 24 h rejection, 1 h ending at midnight, gzip, nodata, partial coverage, a polygon crossing pixels without enclosing their centres, wrong grid orientation, missing hours, interrupted cache and retry. Reject successful HTML responses.
- [ ] Implement `hourly_source(source: str, end_utc, cfg) -> bytes`, `basin_mean(dataset, polygon, weights) -> (mm, coverage)` and `sr sr_precip catalogue --source mrms --resume` using the configured study window. For missing hours use the [Iowa Environmental Mesonet hourly Stage IV archive](https://www.mesonet.agron.iastate.edu/archive/data/2026/09/05/stage4/), pattern `https://mesonet.agron.iastate.edu/archive/data/YYYY/MM/DD/stage4/ST4.YYYYMMDDHH.01h.grib` by UTC end. Local inspection of 365 NOAA archives from `fetch_precip.py:111–115` found only 365 CONUS 24 h bands. IEM probes at 2020100112 and 2026110100 returned HTTP 200, a 1 h precipitation band and valid time minus reference time 3,600 s. Verify every file, including date boundaries. Never divide daily totals into hours.
- [ ] Compute metric area overlap with `wob_regions.gpkg:white_oak_sub1` for every intersecting pixel, caching weights by grid CRS, transform, dimensions and ROI hash. Require valid coverage by configured threshold, proposed 99%. Treat negative, masked or nonfinite pixels as missing. Distinguish unavailable hours from dry hours. Write monthly `end_utc,mm,coverage,status,source_url,sha256` CSV partitions with one row per hour. Stream or discard raw blobs after validated extraction. Use bounded concurrency, rate limiting, backoff and retryable gap reports.
- [ ] MRMS uses the Pass2 hourly keys in `houston/fetch_precip.py:30–37,96–101` across the study window and both dry-hour buffers. Verify duration, valid time and mm units for each product using its metadata. Never reuse the builder's empty-mask-to-zero path at lines 168–170. Gate in task 17.

### Task 12 — Storm windows, selected forcings and leakage-free splits

**Owner** Dev, local. **Files** Create `T/sr_events.py`, `Q/test_events.py`. Depends on 11.

- [ ] Test first with boundary-crossing storms, five versus six dry hours, drizzle, gaps, 4 h rejection, one-hour and midnight events, MRMS missing or dry, duplicates, insufficient real events and fixed-seed ties. Round-trip a BC through an independent parser. Require 24/9/6 at 39 and disjoint storm IDs.
- [ ] Implement `windows(series, dry_hours, wet_mm) -> list`, `select(candidates, cfg) -> list`, `split_events(events, seed, quotas) -> dict`, `write_bc(event, path: Path) -> None`. CLI `sr sr_events select|resolve|publish|verify`. Select from the merged hourly series and write ranked candidates and audit reasons before resolution. YAML screening values are wet ≥0.1 mm/h, heavy peak ≥10 mm/h and extreme peak ≥25 mm/h, operational assumptions rather than official thresholds. Record counts and sensitivity. Do not silently lower the threshold to fill quotas.
- [ ] Work on a continuous UTC series with six known dry hours before and after each event, including a boundary buffer. Keep gaps of up to five dry hours inside the same storm. Duration spans the first wet hour's start through the last wet hour's end. Exclude incomplete separation, unknown hours, events crossing the study limits and storms over 3 h. Do not truncate or slide overlapping windows. Rank by descending total, peak, then UTC. Resolve only selected windows, replacing rejected candidates in rank order.
- [ ] Prefer MRMS over each complete selected window. Trim leading/trailing dry bins, retain actual internal dry bins, and recompute bounds, peak, depth and category. Reject dry windows and recheck `rain.min_class` for either source. If MRMS is unavailable after retries use the complete hourly Stage IV series for that window with `source: stage4` and a reason. Keep one source per event. Record selection bounds, original observations, hashes, coverage and uncertainty about rain beyond the selected window.
- [ ] Exhaust eligible real candidates first. For a shortfall use [NOAA Atlas 14 PFDS for Texas](https://hdsc.nws.noaa.gov/pfds/pfds_map_cont.html?bkmrk=tx) at the sub1 centroid (approximately 29.83887, −95.53678). Preserve the source export, units, coordinates, version and hash. Validate a CSV of `duration_h,return_period_y,depth_mm` for 1/2/3 h and 10/25/50/100/200/500 years. The available `houston/datasets/rainfall_atlas14_100yr.csv` ends at 1,440 minutes and cannot supply this table. Use distinct uniform blocks of depth/duration, flag `source: atlas14, synthetic: true`, document point-to-basin and temporal assumptions, give each a deterministic simulation epoch and group variants of the same design. Avoid near-identical siblings across splits. If unique qualified storms run out, report the shortfall and keep only qualified events.
- [ ] Set `rain.split_counts` to 24 train, 9 val and 6 test for 39 events (target proportions 60%/24%/16%). Allocate intensity strata deterministically, grouping by storm and prioritizing observed holdouts. Never split a group to fill a quota. Freeze the catalogue before simulation. Exclude pilot and calibration controls.
- [ ] Write one `rain/<id>.bc` for both meshes. Use `[Forcing]`, `name=global`, `function=timeseries`, `timeInterpolation=block-To`, time in seconds since event-day UTC midnight, rainfall in `mm day-1`. Start with the initial intensity at TStart, then one row at each hour end with the preceding hour's mm × 24. Verify strictly increasing rows, exact endpoints and integral `Σ(rate_i × Δt_i / 86400)` to within 10⁻⁶ mm. Gate in task 17.

### Task 13 — Private run folders, clocks and output validation

**Owner** Dev, local. **Files** Create `T/sr_run.py`, `Q/test_run.py`. Parallel with 10–12 once 9 is complete.

- [ ] Test first with two concurrent mock runs from one immutable template. Cover relative symlinks in Docker, mixed-case keys, duplicate active keys, one-hour rain, a 23:00–02:00 window, a stale absolute date override, 19 or 21 rank files, mismatched owner/time, missing coordinate, masked finite fill, bad depth, unexpected extra fields, stale outputs and failed rank logs.
- [ ] Implement `stage_run(template: Path, event: dict, run: Path) -> Path`, `clock(event: dict) -> dict`, `validate_run(run: Path, event: dict, ranks: int) -> dict`. CLI `sr sr_run verify --mesh M --event ID`. Publish full run model at `R/runs/M/ID/`. Link read-only static networks, XML, INIs, EXT, fixed boundary BCs and field files. Provide the template mount at the exact symlink target in Docker and a writable run root. Exclude caches, old logs, outputs and restarts. Copy each actual generated MDU plus the base MDU privately. Supply only the event's verified `dflowfm/rainfall.bc`. Preserve `bnd.ext` and rank-specific paths.
- [ ] Set `RefDate=YYYYMMDD` of UTC start day, `TUnit=S`, `TStart=seconds after midnight`, `TStop=TStart+duration_s` even beyond 86400. Clear absolute overrides. Set `MapInterval=900 TStart TStop`. At 18:00 for 3 h expect 64800 and 75600. Setting TStop to duration alone ends the run before it begins. Check every rank. Never regenerate MDUs via a case-sensitive NetFile substitution.
- [ ] After engine exit require exact IDs 0000–0019, one new `DFM_NNNN_map.nc` and completed DIA per rank, no fatal errors, identical decoded UTC timestamps at each 900 s point including endpoints, and exactly 5/9/13 frames. Verify UGRID face connectivity, coordinates, projected CRS, owner variable `mesh2d_flowelem_domain`, consistent owned-face totals and finite unmasked nonnegative depths on owned cells, allowing only configured numerical tolerance. Reject fill sentinels even when finite. Flag anomalous all-dry output, convergence reductions and duplicated ownership. Require depth as sole 2D physical time series. Compare static mesh identity within each resolution. Write `validation.json` including times, file hashes, counts, max depth, wet area and warnings. Gate in tasks 16 and 18.

### Task 14 — Restartable campaign and measured concurrency

**Owner** Dev, local. **Files** Create `T/sr_campaign.py`, `Q/test_campaign.py`. Depends on 9 and 13.

- [ ] Test first with a fake clock and container backend. Cover duplicate start, coordinator death with a live container, lost process after successful maps, hung MPI despite CPU activity, full disk, OOM, explicit retry, unchanged completed rerun, changed BC and second writer. Prove coarse failures block their fine partner. Test a two-job schedule with disjoint physical cores.
- [ ] Implement `reconcile(state, engine) -> dict`, `run_one(mesh, event, slot) -> dict`, `schedule(state, jobs) -> list`. CLI `sr sr_campaign pilot --mesh M`, `init`, `run --mesh M --resume [--jobs 1|2] [--event ID] [--retry-failed]`, `status`, `verify`. Pilot state is separate. Require validated templates and consistent catalogue fingerprints. Keep one scheduler lock and atomically publish state transitions pending → running → done/failed. Persist attempt identity before starting Docker. Check named container labels and process state when resuming. Reattach monitoring, or recover validated completed outputs. Otherwise mark failed with evidence. Preserve failed logs and isolate partial files for retries. Never claim stale results after input drift.
- [ ] Capture UTC, model time, image ID, engine exit code, peak job memory across all ranks (container cgroup peak where available, otherwise conservatively sampled), elapsed time, disk use and OOM state. Monitor increasing simulation timestamps from flushed DIMR progress output with initialization grace and configurable timeout calibrated by pilot. Map size alone is unreliable with `ncNoForcedFlush` and preallocation. On stall collect rank tails, stop only the owned container, retain evidence and mark failed. Pause new work below disk reserve or after resource failure. Gate in tasks 16 and 18.

### Task 15 — Validate spatial fields (stage 4)

**Owner** Ops, host. **Files** `R/landuse_params.yaml`, `R/fields/{coarse,fine}/{manning.xyz,infiltration.xyz,coverage.json}`, `R/checks/pulse/{control,active}/`, `R/checks/pulse/result.json`.

- [ ] Copy the versioned parameter YAML. Run `sr landuse_fields generate --mesh M` for coarse then fine and `sr sr_template pulse` in detached jobs. This diagnostic precedes production assembly. Applying the INI to the final model belongs to task 16.
- [x] **Gate 4.** Require ≥99% valid assignment and no unhandled faces in the final fields. Report parcel, road, unknown and open fallback coverage separately by count and area. The local join on 676,456 faces found 362,874 unmatched parcel centres, 304,220 recovered by roads and 58,654 open fallbacks. Direct matches were 91.33%. Report this explicitly, without counting fallback as observed evidence. Compare class areas between meshes and investigate large shifts. Require the isolated measured infiltration volume within 5% of hand calculation.

### Task 16 — Freeze and trial templates (stage 5)

**Owner** Ops, host. **Files** `R/template/{coarse,fine}/{dimr_config_parallel.xml,dflowfm/,manifest.json}`, `R/checks/pilot/{coarse,fine}/`, `R/checks/resources.json`.

- [ ] **Long jobs, allow hours.** Run `sr sr_template build --mesh coarse`, verify, then `sr sr_campaign pilot --mesh coarse`. Repeat for fine after coarse passes. Use a uniform 3 h stress case (50 mm/h) on both, excluded from the catalogue. Check hashes of staged XYZ versus final coordinates, verify rank network references, solver 6, nonempty 1D partitions, processes 0–19 and `DFM_COMM_DFMWORLD`. Ensure 1D/2D links survive, no placeholder beds, no unintended initial flooding. Save manifests before making templates read-only.
- [x] **Gate 5.** Require task 13 checks on both pilots, identical forcing hashes and clocks, 13 frames each and unchanged template hashes. Record measured memory, elapsed time and actual bytes. Estimate remaining time and disk with observed coarse and fine costs, retained outputs, temporary files, prepared rasters and space for training. Recheck free disk before each batch.
- [ ] Default to one run. Consider two only after the fine trial if twice the larger measured job peak plus configured headroom (proposed 10 GiB) fits current available memory, the host has 40 distinct available physical cores and storage fits. Use `lscpu -p=CPU,CORE,SOCKET` and container affinity to select disjoint groups of 20 physical cores and pin Intel MPI accordingly. Verify actual binding. Measure the first overlapping jobs and revert to one on pressure or reduced throughput. Unknown peak or unreliable pinning means one.

### Task 17 — Publish the event catalogue (stage 6)

**Owner** Ops, host. **Files** `R/rain/{mrms,stage4}/YYYY-MM.csv`, `R/rain/{coverage.json,candidates.csv,selected.json,atlas14.csv,events.yaml}`, `R/rain/{<id>.bc,provenance/<id>.json}`.

- [ ] **Long job, hours to days.** Launch task 11's MRMS catalogue command detached. Cover 2020-10-01 00:00 through 2026-11-01 00:00 UTC with 53,328 hourly intervals plus six-hour edge buffers. Probe archive layout and valid-time interpretation first. Record missing or corrupt hours by month. Retry gaps and exclude windows with unresolved separation. Do not treat a failed source or broad data outage as a shortage of real storms.
- [ ] Run `sr sr_events select`, then `sr sr_events resolve` for selected windows and backfill. Inspect counts by source and intensity. Import the PFDS table with `sr sr_events atlas14 --export <pfds.csv>`. Run `sr sr_events publish` and `sr sr_events verify`.
- [x] **Gate 6.** Require unique IDs, 39 events, documented exclusions or shortfall, legal duration, 24/9/6 split counts, matching BC integrals and endpoints, known provenance, valid source/synthetic combinations and no group leakage. Check one real non-midnight example and every fallback. Repeating with unchanged inputs must reproduce catalogue and BC hashes.

### Task 18 — Execute and release the paired campaign (stage 7)

**Owner** Ops, host. **Files** `R/campaign_state.json`, `R/runs/{coarse,fine}/<id>/{dimr_config_parallel.xml,dflowfm/,attempt-<n>.log,validation.json}`, `R/checks/campaign.json`.

- [ ] Run `sr sr_campaign init`. **Long jobs, many hours to days.** Launch `sr sr_campaign run --mesh coarse --resume --jobs 2` detached using the approved resource limit. Review `status`, diagnose failures, and use targeted `--event ID --retry-failed` after correction. Run fine with the same procedure after coarse completes. Prioritize one train and one val event in the fine queue for F4. Keep test events out of tuning.
- [ ] **Gate 7 per run.** Apply task 13 checks before setting done. Compare partner timestamps and BC hashes. Check map directories from the SR environment against `floodsr/data/prepare_dflowfm.py:62–82`. A matching count alone misses shifted clocks, finite fill values and ghosts.
- [ ] **Release.** Run `sr sr_campaign verify`. Require two verified runs per published event, no pending/running/failed entries, no altered templates and the same split totals as the catalogue. Confirm a second resume schedules zero work. Send F2 the catalogue path, runs root, state path and QA report. Keep model outputs in `D`. The SR pipeline owns prepared files in `flood-sr/flood-sr/data/houston_sub1/`.

## Review evidence for the gates

Single-reviewer probes, repeated against the current trees. `L` is the local v5 cleaned dataset and `K` is the host `Delft3D/src/engines_gpl/dflowfm/packages/dflowfm_kernel/src`. Line references are from hydraulic commit `a2df1d8`, adapter `500cf55` and kernel `18f8ebb239`. These checks justify changes relative to the original stage descriptions.

| Claim | Reproduction and observed result | Proposed change |
|---|---|---|
| A zero exit code is insufficient for conversion | `grep -nE 'skip\|return 0' ../HyDAMOAdapter/src/cli.py` shows skip reporting at 24 and success at 28. `L/adapter_run.log` has intentional skips. | Validate required outputs and distinguish declared skips in task 4. |
| The splitter cannot select one ROI directly | `grep -n add_argument tool/scripts/split_wob_submodels.py` lists only data and tolerance. | Preserve ownership by staging all, then publish sub1. |
| The old boundary summary misses inflow | SQLite `SELECT typerandvoorwaarde,count(*),sum(debiet) FROM hydrologischerandvoorwaarde GROUP BY 1` on `L/submodels/sub1/template.gpkg` returns 7 discharges totalling 20.763 and 4 levels. | Use updated preprocessing and record both boundary types. |
| Channel holes are deliberate and invalid meshes can be saved | `sed -n '397p;799,808p' houston/build_triangular_mesh.py` excludes channels, warns, then saves. | Check non-channel land, links and geometry explicitly. |
| Direct land-use coverage is below 99% | Repeat the spatial joins in local `calibration/tools/build_openda_case.py:197–219` and count unmatched centres before assigning open. 58,654 of 676,456 remain. | Report direct and fallback fractions separately. |
| The pulse test needs its own model | `sed -n '82,90p' "$K/dflowfm_kernel/compute_hydrology/setgrwflowexpl.f90"` limits infiltration by available water. The builder writes the field INI only at lines 926–977. | Use a closed coarse diagnostic first. Attach fields to finished production models afterward. |
| The stock partition script invokes a native binary | `sed -n '145,149p;278,286p' tool/scripts/partition_wob_submodel.py` passes the engine executable to subprocess. Host-only `run_submodels_mpi.py:11–14` documents a glibc crash. | Run the partition command and DIMR inside the same image. |
| The supplied NOAA archive has the wrong accumulation | In local `houston/raw/precip/stage4_archive`, `tar -tf ncep_stage_iv_source_files_20251021.tar` shows `conus_20251021_24h.grb2`. Counting CONUS suffixes via Python tarfile across 365 files returned 365 daily totals. | Use hourly MRMS with verified hourly Stage IV as fallback in task 11. |
| The existing Atlas file cannot supply multiple return periods | `tail -1 houston/datasets/rainfall_atlas14_100yr.csv` starts with `1440,24.0`. | Obtain the short-duration PFDS points only on shortfall. |
| Relative duration conflicts with the builder clock | `sed -n '179,190p' tool/scripts/build_wob_submodel_model.py` derives start and stop from midnight. `python -c "print(3*3600-18*3600)"` gives −54000 seconds for the proposed duration-only end. | Use task 13's absolute offsets and compare decoded UTC. |
| Finite depths and counts alone miss invalid maps | Local rank 0000 reports `_FillValue=-999` and 2,387 ghost faces. Host `floodsr/data/prepare_dflowfm.py:62–79` rejects unequal time coordinates or missing ownership. | Use the owner mask and exact timestamps in task 13. |
