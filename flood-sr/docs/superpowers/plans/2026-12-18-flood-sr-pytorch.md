# flood-sr (PyTorch flood-map super-resolution) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Modular PyTorch reimplementation of Choi et al. 2025 (ResUNet/EDSR/RCAN flood-depth SR) that trains/validates/infers on the paper's PNG pairs and on D-Flow FM `.nc` results (single-file or MPI-partitioned), any integer scale.

**Architecture:** Two-stage data flow: `prepare` turns raw sources into a manifest (+ canonical regular-grid `grid.nc` for D-Flow FM); datasets read only prepared data and emit one sample dict; models only see tensors; engine (train/eval/infer) only sees the dataset/model interfaces and the merged config. Everything is selected by name via a registry and YAML config.

**Tech Stack:** Python 3.12 (WSL Ubuntu), PyTorch (CUDA), numpy, xarray, netCDF4, xugrid, omegaconf, scikit-image, pillow, matplotlib, tqdm, tensorboard, pytest.

**Spec:** `flood-sr/docs/superpowers/specs/2026-12-18-flood-sr-pytorch-design.md` (Vietnamese). Read it before any task.

## Global Constraints

- Project root: `flood-sr/` inside the authors' repo, branch `flood-sr-pytorch`. WSL path `/mnt/g/workspace/github/Deep-Learning-Based-Super-Resolution-Model-for-Urban-Flood-Mapping/flood-sr`.
- Venv lives on WSL ext4 for import speed: `$HOME/.venvs/flood-sr` (created by `scripts/setup_wsl.sh`). Run tests as `~/.venvs/flood-sr/bin/python -m pytest -q` from the project root.
- Comments: minimal, one line, English, only when needed. No multi-line docstrings.
- Dependency rules: `floodsr/models/*` imports nothing from `floodsr/io` or `floodsr/data`; `floodsr/io/*` never imports `torch`; `floodsr/engine/*` uses datasets/models only through the interfaces below.
- Hyperparameters, paths and thresholds come from YAML; no hard-coded paths in code.
- Paper defaults: Adam, LR 1e-4 → 5e-5 after 5000 steps, L1 loss, epochs 800, steps_per_epoch 100, early stopping patience 20, filters 128, ResUNet depth 4, EDSR 32 resblocks, RCAN 10 groups × 5 RCAB, reduction 16, split 700/300.
- Depth classes: non-flood < 0.15 m, mild 0.15–0.30 m, severe > 0.30 m; CSI threshold default 0.15 m.
- Hardware: RTX 500 Ada 4 GB → AMP on by default, base `train.batch_size: 4`.
- Grid convention: `grid.nc` rows are north-up (`y` descending), `x` ascending, cell-centre coordinates, NaN = outside domain.
- Hyperparameter names (spec letters → config keys): F→`filters`, D→`depth`, R→`n_resblocks`, G→`n_groups`, B→`n_rcab`. Spec CLI example `model.F=64` becomes `model.filters=64`.
- A feature is committed only after tester + orchestrator approval; commit messages `feat(flood-sr): …` / `test(flood-sr): …`.

## Review Focus

1. HR and LR D-Flow FM runs with different output intervals → only common timestamps (within tolerance) are used; zero common timestamps raises a clear error naming both ranges. Test: Task 4 `test_time_intersection_*`.
2. Domains with large NaN regions (outside mesh, building holes) → training tiles below `min_valid_frac` are never sampled, losses/metrics ignore NaN cells, all-NaN validation tiles are skipped. Test: Task 6 `test_random_tile_respects_valid_frac`, Task 3 metrics masked tests.
3. Inference input whose size is not a multiple of tile/`input_multiple` (e.g. 37×53 with ResUNet depth 4) → padded then cropped, output exactly `scale×` input. Test: Task 8 `test_predict_array_odd_size`.
4. Mixed sources within one event (HR single file, LR partitioned; a partition with no wet faces) → merges and rasterizes without seams or duplicated ghost cells. Test: Task 4 `test_partitioned_equals_single`, `test_mixed_single_and_partitioned`.
5. Checkpoint used on data with another scale/channel count/variable → `CompatibilityError` before any compute. Test: Task 5 `test_ckpt_mismatch_*`, Task 8 `test_infer_rejects_wrong_scale`.

---

## File map

```
flood-sr/
├── main.py                      CLI: prepare | train | validate | infer
├── pyproject.toml               pytest config, package metadata
├── requirements.txt
├── .gitattributes               * text=auto eol=lf
├── scripts/setup_wsl.sh
├── configs/base.yaml, configs/model/{resunet,edsr,rcan}.yaml, configs/data/{portland_png,dflowfm_example}.yaml
├── floodsr/
│   ├── config.py  registry.py  errors.py
│   ├── io/{gridnc,dflowfm,rasterize,png}.py
│   ├── data/{manifest,prepare,datasets,sampling,transforms,scale}.py
│   ├── models/{base,common,resunet,edsr,rcan}.py
│   ├── engine/{trainer,evaluator,inference,checkpoint}.py
│   ├── losses.py  metrics.py
│   └── utils/{runs,seed,plots}.py
└── tests/ (conftest.py with synthetic fixtures; one test file per module)
```

## Execution waves (for the orchestrator)

- Wave 0 (orchestrator, sequential): Task 0.
- Wave 1 (parallel devs): Task 1 (models), Task 2 (gridnc + png io), Task 3 (metrics/losses/transforms).
- Wave 2 (parallel devs): Task 4 (dflowfm + rasterize, needs Task 2), Task 5 (scale/compat + checkpoint, needs Task 1), Task 6 (manifest + datasets + sampling + PNG prepare, needs Tasks 2, 3).
- Wave 3 (parallel devs): Task 7 (D-Flow FM prepare, needs 4, 6), Task 8 (trainer + evaluator + inference, needs 1, 3, 5, 6).
- Wave 4 (one dev + testers): Task 9 (CLI, configs, README, end-to-end runs).
- Tester gate after every task: independent feature checks + blast-radius on touched interfaces; approval → orchestrator commits.

---

### Task 0: Environment, skeleton, config loader, registry

**Files:**
- Create: `scripts/setup_wsl.sh`, `requirements.txt`, `pyproject.toml`, `.gitattributes`, `floodsr/__init__.py` (+ empty `__init__.py` in each subpackage), `floodsr/config.py`, `floodsr/registry.py`, `floodsr/errors.py`, `configs/base.yaml`, `tests/conftest.py`, `tests/test_config.py`

**Interfaces:**
- Produces:
  - `floodsr.config.CONFIG_DIR: Path` (= `<root>/configs`)
  - `load_config(args: list[str], config_dir: Path = CONFIG_DIR) -> DictConfig` — `args` mixes group selectors `model=<name>`, `data=<name>` and dotlist overrides `a.b=c`; merge order `base.yaml` ← `model/<name>.yaml` (placed under key `model`) ← `data/<name>.yaml` (under key `data`) ← dotlist. Non-group keys like `ckpt=…`, `input=…` land at top level.
  - `floodsr.registry`: `register_model(name) -> decorator`, `get_model_cls(name) -> type`, `register_preparer(source) -> decorator`, `get_preparer(source) -> Callable`, `register_dataset(source)`, `get_dataset_cls(source)`; unknown name raises `KeyError` listing known names.
  - `floodsr.errors`: `class CompatibilityError(ValueError)`, `class ScaleMismatchError(CompatibilityError)`, `class DataPrepError(RuntimeError)`.
  - `base.yaml` keys: `paths.{raw_root, prepared_dir: ~/data/flood-sr, runs_dir: runs}`, `system.{device: cuda, num_workers: 2, seed: 42, amp: true}`, `train.{batch_size: 4, epochs: 800, steps_per_epoch: 100, grad_accum: 1, optimizer: {name: adam, betas: [0.9, 0.999]}, lr_schedule: {milestones: [5000], lrs: [1.0e-4, 5.0e-5]}, early_stopping: {enabled: true, patience: 20}}`, `eval.{wet_threshold: 0.15, depth_classes: [0.15, 0.30], save_figures: 8}`, `infer.{tile_lr: 128, overlap: 16}`.

- [ ] **Step 1: Write `scripts/setup_wsl.sh`** — creates `$VENV_DIR` (default `$HOME/.venvs/flood-sr`) with `uv venv` if `uv` exists else `python3 -m venv`; installs torch from `https://download.pytorch.org/whl/cu128` (override `TORCH_INDEX`), then `pip install -r requirements.txt`; prints `torch.cuda.is_available()` and device name.
- [ ] **Step 2: Run it in WSL** — `bash scripts/setup_wsl.sh`. Expected last lines: `cuda True` and `NVIDIA RTX 500 Ada Generation Laptop GPU`.
- [ ] **Step 3: Write failing tests `tests/test_config.py`**
  - `test_merge_order`: with a tmp config dir (base `train.batch_size: 4`, `model/m.yaml` `name: m, filters: 8`, `data/d.yaml` `source: png`), `load_config(["model=m","data=d","train.batch_size=2","model.filters=16"], tmp)` → `cfg.train.batch_size == 2`, `cfg.model.filters == 16`, `cfg.data.source == "png"`.
  - `test_unknown_group_file_raises`: `model=nope` → `FileNotFoundError` mentioning `nope`.
  - `test_top_level_keys`: `ckpt=a.pt` → `cfg.ckpt == "a.pt"`.
  - `test_registry_unknown_lists_known`: register `"x"`, `get_model_cls("y")` raises `KeyError` whose message contains `"x"`.
- [ ] **Step 4: Run** `~/.venvs/flood-sr/bin/python -m pytest tests/test_config.py -q` → FAIL (import errors).
- [ ] **Step 5: Implement** `config.py` (OmegaConf), `registry.py`, `errors.py`.
- [ ] **Step 6: Run** same command → PASS.
- [ ] **Step 7: Commit** `feat(flood-sr): project skeleton, env setup, config loader, registry`.

---

### Task 1: Models (ResUNet, EDSR, RCAN) + model configs

**Files:**
- Create: `floodsr/models/base.py`, `common.py`, `resunet.py`, `edsr.py`, `rcan.py`, `floodsr/models/__init__.py` (imports the three modules so they register), `configs/model/{resunet,edsr,rcan}.yaml`, `tests/test_models.py`

**Interfaces:**
- Consumes: `floodsr.registry.register_model`.
- Produces:
  - `class SRModel(nn.Module)`: `__init__(self, in_channels: int, out_channels: int, scale: int)`; `@classmethod supported_scale(cls, scale: int, **hp) -> tuple[bool, str]`; `@classmethod input_multiple(cls, **hp) -> int`; `forward(x: Tensor[B,C,h,w]) -> Tensor[B,C_out,h*s,w*s]`.
  - `build_model(model_cfg: Mapping, in_channels: int, out_channels: int, scale: int) -> SRModel` in `models/__init__.py`: looks up `model_cfg["name"]`, passes remaining keys except `name, scale, in_channels, out_channels` as kwargs.
  - `common.factorize_scale(scale: int) -> list[int] | None` (factors in {2,3}, ascending; None if impossible), `Upsampler(filters: int, scale: int)`, `ResBlock(filters: int, res_scale: float = 1.0)`, `ChannelAttention(filters: int, reduction: int)`.
  - Constructors: `ResUNet(in_channels, out_channels, scale, filters=128, depth=4, filter_growth=1)`; `EDSR(..., filters=128, n_resblocks=32, res_scale=1.0)`; `RCAN(..., filters=128, n_groups=10, n_rcab=5, reduction=16)`.
  - Model YAMLs: `name`, `scale: auto`, `in_channels: auto`, `out_channels: auto`, paper hyperparameters, one-line comment with a 4 GB suggestion (e.g. `# 4GB GPU: filters=64 n_groups=5`).
- Architecture per spec §7.2; ResUNet output stage = 1×1 conv then bilinear `F.interpolate(scale_factor=scale)`; EDSR/RCAN: head conv → body → conv → global skip → `Upsampler` → tail conv (no BatchNorm).

- [ ] **Step 1: Write failing tests `tests/test_models.py`** (tiny hparams, CPU):
  - `test_factorize_scale`: `2→[2]`, `4→[2,2]`, `6→[2,3]`, `8→[2,2,2]`, `9→[3,3]`, `5→None`, `7→None`.
  - `test_output_shape[model×scale]`: parametrized over `resunet, edsr, rcan` × `2,3,4,6,8` with `filters=8` and smallest depth/blocks; input `(2,3,16,16)` → output `(2,3,16*s,16*s)`; also `in_channels=1,out_channels=1`.
  - `test_unsupported_scale`: `EDSR.supported_scale(5) == (False, msg)` with `"5"` in msg; `ResUNet.supported_scale(5)[0] is True`.
  - `test_input_multiple`: `ResUNet.input_multiple(depth=4) == 16`; EDSR/RCAN → 1.
  - `test_resunet_param_count`: `ResUNet(3,3,4,filters=128,depth=4,filter_growth=1)` has between 2.0e6 and 6.0e6 params (paper ~3.0M).
  - `test_build_model_from_cfg`: `build_model({"name":"rcan","filters":8,"n_groups":1,"n_rcab":1,"reduction":4,"scale":"auto"}, 1, 1, 4)` returns `RCAN`.
- [ ] **Step 2: Run** `pytest tests/test_models.py -q` → FAIL.
- [ ] **Step 3: Implement** the files above.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(flood-sr): ResUNet, EDSR, RCAN with generic upsampler`.

---

### Task 2: Canonical grid NetCDF + PNG I/O

**Files:**
- Create: `floodsr/io/gridnc.py`, `floodsr/io/png.py`, `tests/test_gridnc.py`, `tests/test_png.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) GridSpec(x0: float, y_top: float, dx: float, nx: int, ny: int, crs: str | None = None)` — `x0` = west edge, `y_top` = north edge; `x_centers() -> ndarray`, `y_centers() -> ndarray` (descending), `refine(scale: int) -> GridSpec`, `coarsen(scale: int) -> GridSpec` (raises `ValueError` if `nx`/`ny` not divisible), `bounds -> tuple[xmin, ymin, xmax, ymax]`.
  - `class GridNcWriter` (context manager): `__init__(path, spec: GridSpec, variables: list[str], times: np.ndarray[datetime64], attrs: dict, chunk: int = 256)`; `write(t_index: int, values: dict[str, ndarray[ny,nx]])`. float32, zlib level 4, chunks `(1, min(chunk,ny), min(chunk,nx))`, `_FillValue` NaN, attrs incl. `dx`, `crs`.
  - `class GridNcReader`: `__init__(path)`; `.spec: GridSpec`, `.times: ndarray`, `.variables: list[str]`, `.attrs: dict`; `read(t_index: int, ys: slice = slice(None), xs: slice = slice(None), variables: list[str] | None = None) -> ndarray[C,h,w] float32`; opens the file lazily per process (safe with DataLoader workers).
  - `read_png(path) -> ndarray[3,H,W] uint8` (drops alpha), `write_png(path, arr: ndarray[C,H,W] uint8)`, `rgb_to_depth(rgb: ndarray[3,H,W] uint8, cmap: str, vmin: float, vmax: float) -> ndarray[1,H,W] float32` (nearest LUT colour, 256 entries), `depth_to_rgb(depth, cmap, vmin, vmax) -> ndarray[3,H,W] uint8`.

- [ ] **Step 1: Write failing tests**
  - `test_gridspec_refine_coarsen_roundtrip`: `GridSpec(0,100,4,10,8).refine(4)` → `dx==1, nx==40, ny==32`, same `x0,y_top`; `.coarsen(4)` back equals original; `coarsen(3)` on nx=40 raises `ValueError`.
  - `test_centers_north_up`: `y_centers()[0] == y_top - dx/2` and strictly decreasing.
  - `test_writer_reader_roundtrip`: write 3 timesteps of random data with NaNs; reader returns identical values (NaN positions equal), `times` equal, `spec` equal, slice read `read(1, slice(2,5), slice(3,7))` has shape `(1,3,4)`.
  - `test_reader_after_fork`: reading in a `torch.utils.data.DataLoader(num_workers=2)` wrapper over a tiny dataset works (skip if torch import fails).
  - `test_png_rgba_dropped`: an RGBA PNG reads as shape `(3,H,W)`.
  - `test_colormap_roundtrip`: `rgb_to_depth(depth_to_rgb(d,"turbo",0,2),"turbo",0,2)` within `2/255+1e-6` of `d`.
- [ ] **Step 2: Run** `pytest tests/test_gridnc.py tests/test_png.py -q` → FAIL.
- [ ] **Step 3: Implement** with `netCDF4` (writer/reader) and `PIL` + `matplotlib.colormaps` (png).
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(flood-sr): canonical grid.nc reader/writer and PNG io`.

---

### Task 3: Metrics, masked loss, normalizer

**Files:**
- Create: `floodsr/metrics.py`, `floodsr/losses.py`, `floodsr/data/transforms.py`, `tests/test_metrics.py`, `tests/test_transforms.py`

**Interfaces:**
- Produces:
  - `masked_l1(pred: Tensor, target: Tensor, mask: Tensor[B,1,H,W]) -> Tensor` (mean over valid cells × channels; 0 if no valid cells, still differentiable).
  - numpy metrics (arrays `[C,H,W]`, `mask` `[1,H,W]` bool): `psnr(pred, target, mask, data_range) -> float`, `ssim(pred, target, mask, data_range) -> float` (skimage `structural_similarity(..., full=True)` per channel, mean of map over mask), `rmse(pred, target, mask) -> float`, `csi(pred, target, mask, threshold) -> float` (NaN if TP+FP+FN == 0), `depth_confusion(pred, target, mask, bounds=(0.15, 0.30)) -> ndarray[3,3] int` (rows = truth class), `class_recall(conf) -> ndarray[3]`.
  - `compute_metrics(pred, target, mask, *, data_range: float, physical: bool, wet_threshold: float, bounds: tuple[float,float]) -> dict[str, float]` → keys `psnr, ssim` always; `rmse, csi, recall_non, recall_mild, recall_severe` only if `physical`.
  - `@dataclass Normalizer(kind: Literal["png","depth"], scale: float)`: `normalize(x)`, `denormalize(x)` (works on numpy and torch), `to_dict()`, `from_dict(d)`; `denormalize` of kind depth clamps ≥ 0.

- [ ] **Step 1: Write failing tests**
  - `test_psnr_known`: target zeros, pred all 0.1, range 1 → `20.0 ± 1e-6`.
  - `test_metrics_ignore_masked`: put 1e6 into masked-out cells of pred → rmse/psnr identical to clean pred.
  - `test_csi_known`: 4 cells truth `[0.2,0.2,0,0]`, pred `[0.2,0,0.2,0]`, thr 0.15 → `1/3`.
  - `test_confusion_classes`: values `0.1, 0.2, 0.5` hit rows 0/1/2 diagonal; recall all 1.0.
  - `test_masked_l1_grad`: mask all zeros → loss 0 and `.backward()` works.
  - `test_compute_metrics_png_mode`: `physical=False` → keys exactly `{"psnr","ssim"}`.
  - `test_normalizer_roundtrip_and_clamp`: depth scale 2.0: `denormalize(normalize(x)) == x`; `denormalize(-0.1) == 0`; `from_dict(to_dict())` equal.
- [ ] **Step 2: Run** `pytest tests/test_metrics.py tests/test_transforms.py -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(flood-sr): masked metrics, L1 loss, normalizer`.

---

### Task 4: D-Flow FM reading (single/partitioned) + rasterization

**Files:**
- Create: `floodsr/io/dflowfm.py`, `floodsr/io/rasterize.py`, `tests/test_dflowfm.py`, `tests/test_rasterize.py`, fixtures in `tests/ugrid_fixtures.py` (`make_ugrid_map(tmp_path, partitions: int, ghost: bool, times, dx) -> Path|list[Path]` writing tiny UGRID files that mimic D-Flow FM: `mesh2d` topology, `mesh2d_face_x/y`, node coords, `mesh2d_face_nodes`, `mesh2d_waterdepth(time, mesh2d_nFaces)`, `mesh2d_flowelem_domain`, `mesh2d_flowelem_globalnr`, `time`).

**Interfaces:**
- Consumes: `GridSpec` (Task 2), `DataPrepError` (Task 0).
- Produces:
  - `find_map_files(path: str | Path) -> list[Path]` — file → `[file]`; dir → all `*_map.nc`; glob → matches; sorted; empty → `DataPrepError`.
  - `open_map(path) -> xu.UgridDataset` — one file → open; many `*_NNNN_map.nc` → drop ghost faces per partition (`mesh2d_flowelem_domain != partition number`) then `xu.merge_partitions`.
  - `common_times(t_hr: ndarray, t_lr: ndarray, tolerance_s: float) -> tuple[ndarray[int], ndarray[int], ndarray[datetime64]]` — index pairs + times; none → `DataPrepError` with both ranges in the message.
  - `select_time_indices(n: int, stride: int = 1, time_range: tuple | None = None, times=None) -> ndarray[int]`.
  - `mesh_bounds(uds) -> tuple[float,float,float,float]`, `median_face_size(uds) -> float`.
  - `aligned_grids(bounds: tuple, dx_hr: float, scale: int, crs: str | None) -> tuple[GridSpec, GridSpec]` (hr, lr) — origin snapped outward to multiples of `dx_lr = scale*dx_hr`, extents multiples of `dx_lr`; `lr.refine(scale) == hr`.
  - `face_index_map(grid: xu.Ugrid2d, spec: GridSpec) -> ndarray[ny,nx] int64` (−1 outside; via `grid.locate_points`), `rasterize(values: ndarray[n_faces], index_map) -> ndarray[ny,nx] float32` (NaN where −1).

- [ ] **Step 1: Write failing tests**
  - `test_find_map_files_variants`: file, directory with 3 partitions, glob; empty dir raises `DataPrepError`.
  - `test_partitioned_equals_single`: same field written as 1 file and as 3 partitions with ghost cells → `open_map` face values sorted by (x,y) identical, face count equal (no duplicates).
  - `test_mixed_single_and_partitioned`: HR single file + LR partitioned (one partition all dry) both open and rasterize without NaN seams inside the domain.
  - `test_time_intersection_partial`: HR hourly 0–10 h, LR half-hourly 0–6 h → 7 common times; `test_time_intersection_none` raises `DataPrepError` with both ranges in text.
  - `test_aligned_grids`: bounds `(1.3, 2.7, 41.1, 30.2)`, `dx_hr=1`, `scale=4` → lr `x0 % 4 == 0`, `y_top % 4 == 0`, covers bounds, `lr.refine(4) == hr`.
  - `test_rasterize_regular_mesh_exact`: a regular 4 m quad mesh rasterized onto a 4 m grid aligned with it reproduces face values exactly; cells outside mesh are NaN.
  - `test_rasterize_block_consistency`: field constant per 4 m face → HR (1 m) 4×4 block means equal LR (4 m) values.
- [ ] **Step 2: Run** `pytest tests/test_dflowfm.py tests/test_rasterize.py -q` → FAIL.
- [ ] **Step 3: Implement** with `xugrid`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Real-data smoke** (tester also repeats): open `/mnt/g/workspace/github/delft3d_dhydamo/houston/houston_white_oak_bayou_v5_cleaned/submodels/sub1/delft3d_model/dflowfm/output/` (partitioned), print face count, `median_face_size`, time count; rasterize one timestep at `dx = median_face_size` and save a quick PNG to `/tmp` — no seams visible along partition borders.
- [ ] **Step 6: Commit** `feat(flood-sr): D-Flow FM partition merge and aligned rasterization`.

---

### Task 5: Scale inference, compatibility checks, checkpoint format

**Files:**
- Create: `floodsr/data/scale.py`, `floodsr/engine/checkpoint.py`, `tests/test_scale.py`, `tests/test_checkpoint.py`

**Interfaces:**
- Consumes: `SRModel`, `build_model` (Task 1); `CompatibilityError`, `ScaleMismatchError` (Task 0).
- Produces:
  - `scale_from_shapes(pairs: Iterable[tuple[str, tuple[int,int], tuple[int,int]]]) -> int` — `(name, hr_hw, lr_hw)`; non-integer, anisotropic or inconsistent → `ScaleMismatchError` listing offending names (max 10).
  - `scale_from_dx(dx_hr: float, dx_lr: float, rtol: float = 1e-6) -> int`.
  - `@dataclass(frozen=True) ModelSpec(name: str, hparams: dict, scale: int, in_channels: int, out_channels: int)`.
  - `resolve_model_spec(model_cfg: Mapping, *, data_scale: int, data_channels: int, patch_lr: int | None) -> ModelSpec` — implements spec §7.3 checks 2–5; `"auto"` resolves from data.
  - `check_ckpt_compat(ckpt_meta: Mapping, *, data_scale: int, data_channels: int, variables: list[str], normalizer: dict | None = None) -> None` (spec §7.3 check 6).
  - `save_checkpoint(path, *, model, model_spec: ModelSpec, normalizer: dict, variables: list[str], optimizer=None, scheduler=None, scaler=None, epoch=0, step=0, best_val=inf, cfg: dict)`; `load_checkpoint(path, map_location="cpu") -> dict`; `model_from_checkpoint(ckpt: dict) -> tuple[SRModel, ModelSpec]`.

- [ ] **Step 1: Write failing tests**
  - `test_scale_from_shapes_ok`: `[("a",(256,256),(64,64))]*3` → 4; `(384,384),(64,64)` → 6.
  - `test_scale_non_integer`/`test_scale_anisotropic`/`test_scale_inconsistent`: raise `ScaleMismatchError`; inconsistent message names the odd pair.
  - `test_scale_from_dx`: `(1.0, 8.0)` → 8; `(1.0, 4.5)` raises.
  - `test_resolve_auto`: `scale: auto, in_channels: auto` with data 6/1 → `ModelSpec(scale=6, in_channels=1, out_channels=1)`.
  - `test_resolve_explicit_mismatch`: `scale: 8` vs data 4 → `CompatibilityError` mentioning `8` and `4`.
  - `test_resolve_unsupported_scale`: EDSR with data scale 5 → `CompatibilityError` suggesting `resunet`.
  - `test_resolve_patch_multiple`: ResUNet depth 4, `patch_lr=40` → error naming `16`.
  - `test_ckpt_mismatch_scale` / `test_ckpt_mismatch_variables`: raise `CompatibilityError`.
  - `test_checkpoint_roundtrip`: save tiny RCAN, load, `model_from_checkpoint` output equals original on a fixed input.
- [ ] **Step 2: Run** `pytest tests/test_scale.py tests/test_checkpoint.py -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(flood-sr): scale detection, compatibility checks, checkpoint format`.

---

### Task 6: Manifest, datasets, tile sampling, PNG prepare

**Files:**
- Create: `floodsr/data/manifest.py`, `floodsr/data/sampling.py`, `floodsr/data/datasets.py`, `floodsr/data/prepare.py` (dispatcher + `prepare_png`), `configs/data/portland_png.yaml`, `tests/test_sampling.py`, `tests/test_datasets.py`, `tests/test_prepare_png.py`

**Interfaces:**
- Consumes: `read_png`, `rgb_to_depth`, `GridNcReader` (Task 2); `Normalizer` (Task 3); `scale_from_shapes`, `scale_from_dx` (Task 5); registry (Task 0).
- Produces:
  - `@dataclass Manifest(source: str, scale: int, channels: int, variables: list[str], normalizer: dict, splits: dict[str, list[dict]], meta: dict)`; `save(path)`, `load(path) -> Manifest` (YAML). PNG entries `{"name","hr","lr"}`; grid entries `{"event","hr","lr","t_indices": list[int]}`.
  - `prepare(cfg) -> Path` — `get_preparer(cfg.data.source)(cfg.data, out_dir)` with `out_dir = paths.prepared_dir / data.name`; returns manifest path; idempotent (re-run overwrites manifest, skips already-extracted archive).
  - `prepare_png(data_cfg, out_dir) -> Manifest` — config keys `archive` (optional zip, relative to config file's repo root), `hr_dir`, `lr_dir`, `split: {mode: random, ratios: {train: 0.7, val: 0.3}, seed: 42}` with optional `counts: {train: 700, val: 300}` taking precedence, optional `colormap: {name: turbo, vmin, vmax}`; pairs by filename, logs unmatched names, infers scale via `scale_from_shapes`; normalizer `png/255` or, with colormap, `depth/vmax`.
  - `fixed_tiles(ny: int, nx: int, patch: int) -> list[tuple[int,int]]` (stride = patch, last tile flush with edge), `random_tile(rng, valid_lr: ndarray[ny,nx] bool, patch: int, min_valid_frac: float, wet_lr: ndarray[ny,nx] bool | None = None, min_wet_frac: float = 0.0, max_tries: int = 50) -> tuple[int,int] | None` (uses an integral image; `wet_lr` = LR depth > `sampling.wet_threshold` at the drawn timestep).
  - `class SRDataset(Dataset)` with `channels`, `scale`, `variables`, `normalizer`; items = dict `lr, hr, mask, meta` per spec §6.3.
  - `PngPairDataset(manifest, split, data_cfg, train: bool, length: int | None)`; `GridPairDataset(manifest, split, data_cfg, train: bool, length: int | None)`; `build_dataset(manifest, split, data_cfg, train, length=None) -> SRDataset` (train datasets draw a random `(entry, t, tile)` per index; `length` = `steps_per_epoch * batch_size`; eval datasets enumerate entries × t × `fixed_tiles`, skipping tiles with zero valid cells). `patch_lr: null` → whole image.

- [ ] **Step 1: Write failing tests**
  - `test_fixed_tiles_cover`: `fixed_tiles(100, 70, 32)` covers every cell, all tiles inside bounds.
  - `test_random_tile_respects_valid_frac`: valid mask with a 20×20 valid square in a 100×100 grid, patch 16, `min_valid_frac=0.9` → every returned tile has ≥ 90% valid; all-invalid mask → `None`.
  - `test_random_tile_min_wet`: all valid, wet only in a 16×16 corner, `min_wet_frac=0.5` → every tile ≥ 50% wet.
  - `test_prepare_png_pairs_and_split` (synthetic zip: 10 HR 32×32 RGBA + 12 LR 8×8 RGB, two LR extras): manifest scale 4, 10 pairs, split counts 7/3 with `ratios`, deterministic with seed, unmatched names logged.
  - `test_prepare_png_scale_mismatch`: one LR 16×16 → `ScaleMismatchError`.
  - `test_png_dataset_item`: `lr (3,8,8)`, `hr (3,32,32)`, `mask` all ones, values in [0,1].
  - `test_grid_dataset_item_alignment` (synthetic hr/lr `grid.nc` where LR = 4×4 block mean of HR, NaN outside a polygon): for every item, `avgpool4(hr*mask) ≈ lr` on fully valid blocks; `mask==0` exactly where HR is NaN; no NaN in `lr`/`hr` tensors.
  - `test_grid_dataset_eval_deterministic`: two passes give identical items.
- [ ] **Step 2: Run** `pytest tests/test_sampling.py tests/test_datasets.py tests/test_prepare_png.py -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Real-data check**: `prepare` on `configs/data/portland_png.yaml` (archive `../Input/crop-resize.zip`, `hr_dir: crop-resize/crop-resize/x1`, `lr_dir: crop-resize/crop-resize/x4`, counts 700/300) → manifest scale 4, 1000 pairs, 89 unmatched logged.
- [ ] **Step 6: Commit** `feat(flood-sr): manifest, datasets, tile sampling, PNG prepare`.

---

### Task 7: D-Flow FM prepare → grid.nc pairs

**Files:**
- Create: `floodsr/data/prepare_dflowfm.py` (registered as preparer `dflowfm`), `configs/data/dflowfm_example.yaml`, `tests/test_prepare_dflowfm.py`

**Interfaces:**
- Consumes: Task 4 functions, `GridNcWriter` (Task 2), `Manifest` (Task 6), `scale_from_dx` (Task 5).
- Produces: `prepare_dflowfm(data_cfg, out_dir) -> Manifest`. Config keys: `variables: {depth: mesh2d_waterdepth}`, `dx_hr`, `scale` or `dx_lr`, `bbox: null | [xmin,ymin,xmax,ymax]`, `crs: null`, `time: {tolerance_s: 1, stride: 1, range: null, drop_initial_dry: true}`, `events: [{name, hr, lr, split}]`, `split: {mode: by_event | by_time | random, ratios, seed}`, `patch_lr: 64`, `sampling: {min_valid_frac: 0.5, min_wet_frac: 0.0, wet_threshold: 0.01}`, `normalize: {depth_scale: auto}`.
  - Per event: `open_map` both, `common_times`, `aligned_grids` on bbox or intersection of both mesh bounds, `face_index_map` once per resolution, then per timestep rasterize → clamp negatives to 0 → `GridNcWriter.write`; warns (logging) if `median_face_size` deviates > 50% from configured dx or NaN fractions differ > 5 pp.
  - `drop_initial_dry`: drop leading timesteps where HR max depth < `wet_threshold`.
  - `depth_scale: auto` = 99.9th percentile of finite HR depth over train-split timesteps (sampled ≤ 50 timesteps), stored in manifest normalizer.
  - Output `out_dir/<event>/{hr,lr}.nc` + `out_dir/manifest.yaml`.

- [ ] **Step 1: Write failing tests** (synthetic UGRID fixtures from `tests/ugrid_fixtures.py`; HR 1 m mesh, LR 4 m mesh, 2 events, LR partitioned):
  - `test_prepare_dflowfm_outputs`: both `hr.nc`/`lr.nc` exist per event, `lr.spec.refine(4) == hr.spec`, common times only, manifest `scale == 4`, `channels == 1`, `variables == ["depth"]`.
  - `test_prepare_by_event_split`: events land in their configured splits.
  - `test_prepare_depth_scale_auto`: normalizer scale equals numpy 99.9th percentile of train HR depth (rtol 1e-6).
  - `test_prepare_idempotent`: running twice gives identical files' data and manifest.
  - `test_prepare_dx_conflict`: `dx_hr=1, scale=4, dx_lr=8` → `DataPrepError`.
- [ ] **Step 2: Run** `pytest tests/test_prepare_dflowfm.py -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Real-data smoke**: a config using the Houston partitioned output as both HR and LR (`dx_hr` = rounded median face size, `scale: 2`, `time.stride` large so ≤ 5 timesteps) runs `prepare` end to end in < 10 min and writes valid `grid.nc` files.
- [ ] **Step 6: Commit** `feat(flood-sr): D-Flow FM prepare to aligned grid.nc pairs`.

---

### Task 8: Trainer, evaluator, tiled inference

**Files:**
- Create: `floodsr/engine/trainer.py`, `floodsr/engine/evaluator.py`, `floodsr/engine/inference.py`, `floodsr/utils/{runs,seed,plots}.py`, `tests/test_trainer.py`, `tests/test_evaluator.py`, `tests/test_inference.py`

**Interfaces:**
- Consumes: Tasks 1, 3, 5, 6 (and Task 4/2 for D-Flow FM/grid inference input).
- Produces:
  - `make_run_dir(runs_dir, model_name, data_name, scale, tag=None) -> Path` (`YYYYmmdd-HHMM_<model>_<data>_x<scale>[_tag]`, creates `checkpoints/`, `figures/`, `tb/`, writes `config.yaml`).
  - `train(cfg) -> Path` — loads manifest, builds datasets (`train`, `val`), `resolve_model_spec`, model, Adam, `LambdaLR` piecewise per `train.lr_schedule` (per optimizer step), `torch.autocast` (bf16 if supported else fp16 + `GradScaler`) when `system.amp`, grad accumulation, per-epoch val loss/PSNR/SSIM, early stopping, `best.pt`/`last.pt`, `metrics.csv` (`epoch, step, lr, train_loss, val_loss, val_psnr, val_ssim, epoch_time_s`), TensorBoard, total train time in `summary.json`; `resume=<ckpt>` continues from `last.pt`. CUDA OOM → re-raise as `RuntimeError` whose message suggests `train.batch_size`, `data.patch_lr`, `model.filters`.
  - `evaluate(cfg) -> dict` — `ckpt` + `split` (default `val`); `check_ckpt_compat`; SR and bicubic baseline (`F.interpolate(lr, scale_factor=s, mode="bicubic", align_corners=False)`), metrics on de-normalized values (`physical` = normalizer kind depth); writes `per_sample.csv`, `summary.csv` (mean/median/std per method×metric), `eval.save_figures` comparison figures HR/LR/SR/|err|.
  - `predict_array(model, lr: ndarray[C,h,w], *, scale: int, tile_lr: int, overlap: int, multiple: int, device, amp: bool) -> ndarray[C,h*s,w*s]` — NaN→0 before model, reflect-pad to multiple, overlapping tiles blended with a separable linear-ramp weight window, crop back.
  - `infer(cfg) -> Path` — `ckpt`, `input` (grid `.nc`, D-Flow FM file/dir/glob, PNG file or dir), `output`; D-Flow FM input is rasterized at `dx_lr = ckpt dx_hr * scale` on `aligned_grids` of its mesh bounds; output `sr.nc` (`GridNcWriter`, `spec.refine(scale)`, all timesteps, attrs `model, checkpoint, scale`), NaN where HR mask invalid (default LR mask nearest-upsampled; `infer.hr_mask` = D-Flow FM net/map file or `grid.nc` → its rasterized validity); PNG → PNG.
  - Checkpoint meta must also store `dx_hr` (grid sources) for D-Flow FM inference.

- [ ] **Step 1: Write failing tests** (CPU, tiny models, synthetic data from Task 6/7 fixtures):
  - `test_lr_schedule`: milestones `[3]`, lrs `[1e-4,5e-5]` → lr at steps 0..2 = 1e-4, step 3+ = 5e-5.
  - `test_train_smoke_png`: 2 epochs × 2 steps on synthetic PNG manifest → run dir has `best.pt`, `last.pt`, `metrics.csv` with 2 rows, `config.yaml`.
  - `test_early_stopping`: patience 1 with constant val loss stops after 2 epochs (epochs=10).
  - `test_resume`: resume from `last.pt` continues at epoch 3, step count continues.
  - `test_evaluate_outputs`: `summary.csv` contains rows for `sr` and `bicubic` with `psnr, ssim`; grid source also `rmse, csi, recall_*`.
  - `test_predict_array_tiled_equals_full`: tiny fixed-weight EDSR (eval mode); `predict_array` with tile 16/overlap 4 vs full forward on 40×40 → max abs diff < 1e-4.
  - `test_predict_array_odd_size`: ResUNet depth 2 on 37×53 → output shape `(C, 37*s, 53*s)`.
  - `test_infer_grid_nc`: output `sr.nc` has same timesteps as input, `spec == input.spec.refine(s)`, NaN where LR NaN.
  - `test_infer_rejects_wrong_scale`: checkpoint scale 4 on manifest/input with scale 2 (grid input whose `dx` ≠ ckpt `dx_hr*4`) → `CompatibilityError`.
- [ ] **Step 2: Run** `pytest tests/test_trainer.py tests/test_evaluator.py tests/test_inference.py -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(flood-sr): trainer, evaluator with bicubic baseline, tiled inference`.

---

### Task 9: CLI, configs, README, end-to-end runs

**Files:**
- Create: `main.py`, `README.md`, `tests/test_cli.py`
- Modify: `configs/model/*.yaml` comments with the measured 4 GB settings.

**Interfaces:**
- Consumes: `load_config`, `prepare`, `train`, `evaluate`, `infer`.
- Produces: `python main.py {prepare|train|validate|infer} [group=… key=…]`; `validate`/`infer` take `ckpt=`; `infer` takes `input=`, `output=`; exit code 2 with a one-line message on `CompatibilityError`/`DataPrepError`/`KeyError` from the registry.

- [ ] **Step 1: Write failing tests `tests/test_cli.py`** (subprocess on synthetic configs in tmp): `prepare` → manifest; `train … train.epochs=1 train.steps_per_epoch=1 system.device=cpu` → run dir; `validate ckpt=…` → `summary.csv`; `infer` → output file; bad scale → exit 2, stderr one line containing `scale`.
- [ ] **Step 2: Run** `pytest tests/test_cli.py -q` → FAIL.
- [ ] **Step 3: Implement `main.py`.**
- [ ] **Step 4: Run** full suite `pytest -q` → all PASS.
- [ ] **Step 5: GPU end-to-end (WSL)**: `python main.py prepare data=portland_png`; then for each of `resunet, edsr, rcan`: `python main.py train model=<m> data=portland_png train.epochs=2 <4GB overrides>` → no OOM; record peak `torch.cuda.max_memory_allocated` and s/epoch; `validate` → SR PSNR > bicubic PSNR is *not* required after 2 epochs, only that numbers are finite; `infer` on 3 val PNGs writes PNGs.
- [ ] **Step 6: README** — setup, prepare/train/validate/infer commands for PNG and D-Flow FM, config layout, measured 4 GB settings, list of deviations from the authors' code (spec §7.2).
- [ ] **Step 7: Commit** `feat(flood-sr): CLI entry point, README, end-to-end verified`.
