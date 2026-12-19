# flood-sr

Modular PyTorch reimplementation of Choi et al. (2025), *Comparative Evaluation of Deep Learning-Based Super-Resolution Models for Urban Flood Mapping*, supporting the paper's PNG pairs and D-Flow FM `.nc` outputs (single-file or MPI-partitioned) at arbitrary integer scales.

## Setup (WSL2)

```bash
cd flood-sr
bash scripts/setup_wsl.sh
```

This creates `$HOME/.venvs/flood-sr` on the WSL ext4 filesystem (override with `VENV_DIR` or `TORCH_INDEX`), installs CUDA PyTorch and `requirements.txt`, and prints CUDA availability. Run commands with `~/.venvs/flood-sr/bin/python` (abbreviated `python` below).

Run tests:

```bash
~/.venvs/flood-sr/bin/python -m pytest -q
```

## CLI Commands

```bash
python main.py {prepare|train|validate|infer} [model=<name>] [data=<name>] [key=value ...]
```

Exit code `2` (single-line message on stderr) is returned for compatibility, data-preparation, or unknown registry-name errors.

### Paper PNG Dataset (`portland_png`)

```bash
python main.py prepare data=portland_png
python main.py train model=rcan data=portland_png
RUN=$(ls -td runs/*_rcan_portland_png_x4 | head -1)  # latest run dir printed by train
python main.py validate ckpt=$RUN/checkpoints/best.pt
python main.py infer ckpt=$RUN/checkpoints/best.pt input=/path/to/lr_pngs output=/path/to/sr_pngs
```

### D-Flow FM `.nc` Dataset

Edit `configs/data/dflowfm_example.yaml` (or create a new `configs/data/<name>.yaml`) with your HR/LR output paths, `dx_hr`, and `scale`, then run:

```bash
python main.py prepare data=dflowfm_example
python main.py train model=edsr data=dflowfm_example
RUN=$(ls -td runs/*_edsr_dflowfm_example_x* | head -1)  # latest run dir printed by train
python main.py validate ckpt=$RUN/checkpoints/best.pt
python main.py infer ckpt=$RUN/checkpoints/best.pt input=/path/to/lr.nc output=sr.nc
```

`infer` accepts a prepared regular-grid `lr.nc`, a raw D-Flow FM `*_map.nc` file/directory/glob (rasterized automatically using `dx_hr * scale` from the checkpoint; no HR run needed), or a PNG file/directory. Set `infer.hr_mask=/path/to/hr_net_or_grid.nc` to mask outputs against a fine mesh.

`validate` loads the training `data` config and `paths.prepared_dir` from the checkpoint when `data=` is omitted, or evaluates against another prepared dataset when `data=<other>` is supplied.

## Production CI/CD

GitHub Actions runs the full test suite with Python 3.12 and CPU PyTorch on every push and pull request. After CI passes for a push to `main` in the private repository, the deployment job updates homeserver to that commit and runs a one-epoch EDSR training job on the V100 followed by pytest. Pull request jobs run on GitHub-hosted runners. Keep the homeserver runner restricted to this private repository and give workflow write access only to trusted collaborators.

1. Copy `scripts/install_runner.sh` from this revision to `~/install-flood-sr-runner.sh` on `homeserver` as `quanh`.
2. Make `cyborgkid0110/flood-super-resolution` private before registering the runner.
3. In **Settings → Actions → Runners → New self-hosted runner**, select **Linux** and copy the registration token. Run the installer on `homeserver` as `quanh`.

   ```bash
   read -rsp 'Runner registration token: ' RUNNER_TOKEN
   printf '\n'
   bash ~/install-flood-sr-runner.sh https://github.com/cyborgkid0110/flood-super-resolution "$RUNNER_TOKEN"
   unset RUNNER_TOKEN
   ```

   The installer configures `~/actions-runner` with the `homeserver` label and starts the `flood-sr-runner.service` user unit. Run `loginctl enable-linger "$USER"` to keep the runner active after logout and start it at boot. If host policy denies that command, ask the host administrator to enable lingering. Check the service with `systemctl --user status flood-sr-runner.service` or `journalctl --user -u flood-sr-runner.service`.
4. In **Actions → Deploy to homeserver → Run workflow**, select `main` to run CI and deploy the current commit. Subsequent successful `main` pushes deploy automatically.

The deploy job uses the existing `~/miniforge3/envs/flood-sr` environment and `~/Documents/workspace/github/flood-sr` checkout. To use another checkout, set the repository Actions variable `DEPLOY_DIR` to its absolute path. Deployment refuses local changes, skips commits superseded on `main`, and uses the job token for the private fetch. It installs requirements when their contents change and keeps the production CUDA PyTorch build.

## Configuration Layout and Overrides

Configs are merged in order with OmegaConf:

1. `configs/base.yaml` — paths (`raw_root`, `prepared_dir`, `runs_dir`), system (`device`, `num_workers`, `seed`, `amp_dtype`), `train`, `eval`, `infer`.
2. `configs/model/<name>.yaml` — `resunet`, `edsr`, `rcan` (loaded under `model`).
3. `configs/data/<name>.yaml` — `portland_png`, `dflowfm_example` (loaded under `data`).
4. CLI dotlist overrides — `key.subkey=value` (top-level keys like `ckpt=`, `input=`, `output=`, `split=`, `resume=`, `tag=`).

Model hyperparameter keys: `model.filters`, `model.depth`, `model.filter_growth` (ResUNet); `model.n_resblocks`, `model.res_scale` (EDSR); `model.n_groups`, `model.n_rcab`, `model.reduction` (RCAN).

Set `paths.prepared_dir` on WSL ext4 (default `~/data/flood-sr`) to avoid slow `/mnt/*` I/O.

## Measured 4 GB GPU Settings

Measured in WSL2 on an **NVIDIA RTX 500 Ada Generation Laptop GPU (4 GB)** with `portland_png` (LR 64×64 → HR 256×256, scale 4×, `system.amp_dtype=auto` (bf16), `train.batch_size=4`, 2 epochs × 5 train steps + 300 val samples):

| Model | Config | Peak VRAM (MiB) | Epoch 2 time (s) | Smaller 4 GB fallback (for larger patches/scales) |
|---|---|---:|---:|---|
| `resunet` | paper (`filters=128, depth=4, filter_growth=1`) | 150 | 6.5 | `model.filters=64` |
| `edsr` | paper (`filters=128, n_resblocks=32`) | 634 | 9.7 | `model.filters=64 model.n_resblocks=16` |
| `rcan` | paper (`filters=128, n_groups=10, n_rcab=5`) | 1110 | 15.7 | `model.filters=64 model.n_groups=5` |

All three paper configurations fit comfortably in 4 GB VRAM at batch 4 with AMP enabled.

## Deviations from the Authors' Code

- **Arbitrary integer scale:** EDSR and RCAN use a generic `Upsampler` factorizing `scale = 2^a * 3^b` into PixelShuffle ×2/×3 blocks (×2, ×3, ×4, ×6, ×8, ×9, ×12, …), and ResUNet uses bilinear `scale_factor=scale` for any integer `>= 2`, instead of hard-coded 4× upsampling.
- **ResUNet width (`filter_growth: 1`):** Defaults to constant filter count across encoder/decoder levels (4.43M parameters at `filters=128, depth=4`; paper reports ~3.0M) instead of doubling filters (`filter_growth: 2`, 128→2048) as in the original notebook.
- **Uniform normalization:** All three models share the dataset normalizer (`png`: `/255` to `[0, 1]`; `depth`: `/depth_scale` from the 99.9th train percentile); the original ResUNet notebook did not normalize inputs.
- **Masked loss and metrics:** NaN cells outside the computational domain are masked out of L1 loss, PSNR, SSIM, RMSE, CSI, and depth-class recall rather than treated as dry (`0 m`).
- **CSI threshold and depth classes:** Default `eval.wet_threshold: 0.15` m (paper did not state a CSI threshold) and `eval.depth_classes: [0.15, 0.30]` m, both configurable in `configs/base.yaml`.
- **Bicubic baseline and framework:** `validate` always evaluates a bicubic upsampling baseline alongside SR. Implemented in PyTorch with AMP, OmegaConf YAML configs, and scriptable CLI instead of TensorFlow/Keras notebooks.

## Extending

### Add a new model

1. Create `floodsr/models/<name>.py` subclassing `SRModel` (`floodsr/models/base.py`), implementing `supported_scale`, `input_multiple`, and `forward`, decorated with `@register_model("<name>")`.
2. Import the module in `floodsr/models/__init__.py` so it registers on import.
3. Add `configs/model/<name>.yaml` with `name: <name>`, `scale: auto`, `in_channels: auto`, `out_channels: auto`, and default hyperparameters.

No changes to `engine/` or `main.py` are needed.

### Add a new data source

1. Implement a preparer decorated with `@register_preparer("<source>")` that converts raw files into `grid.nc` pairs (`floodsr/io/gridnc.py`) and returns `Manifest(source="grid", ...)` (`floodsr/data/manifest.py`) to reuse `GridPairDataset`. If a custom storage format is required, also register a dataset with `@register_dataset("<source>")` subclassing `SRDataset`.
2. Import the preparer in `floodsr/data/prepare.py` (or register it before dispatch) and add `configs/data/<name>.yaml` with `source: <source>`.
