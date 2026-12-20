# Plan: flood-sr on production (V100) + CI/CD + Houston sub1 training

Spec: `docs/superpowers/specs/2026-12-19-houston-sub1-dataset-production-design.md` (stages 8-9, §6, §7).
Hydraulics plan (stages 1-7, produces the event runs): `docs/superpowers/plans/2026-12-19-houston-sub1-hydraulics.md`.

Goal: train and evaluate ResUNet/EDSR/RCAN on a real D-Flow FM fine/coarse (x4) dataset of Houston sub1 on `homeserver` (V100 16 GB), with code shipped by CI/CD from GitHub.

**Status, 2026-12-19.** F1, F2 and F3 are implemented through `37a6290`. CI/CD is written but not live. The repository is still public and the homeserver runner is unregistered. F4 and F5 depend on validated coarse/fine pairs.

## Deviations / decisions log — 2026-12-19

- **Hydraulic handoff.** Gate 6 verified `events.yaml` (SHA-256 prefix `11da71a3`). With `rain.min_class: heavy`, 21 observed storms and 18 Atlas 14 designs give 39 events split 24/9/6. All 18 designs and six observed heavy storms are in train. Train has no observed extreme storm. Validation and test contain only observed storms.
- **Campaign.** The coarse phase started at 13:17Z with `--jobs 2` and CPU sets 0–19 and 20–39. Fine runs follow coarse. F4 needs both train and validation data for a training run with validation.
- **F2.** The anchored `/data/` rule in `flood-sr/.gitignore` keeps `configs/data/` visible to Git. The generator writes YAML to stdout by default. Use `--out configs/data/houston_sub1.yaml` to save it.
- **F4 pilot (2026-12-20).** 4 pairs (1 train, 1 val, 2 test), EDSR 5x50 steps on V100 fp16: HR 1924x2256 at 4 m and LR 481x564 at 16 m are aligned (LR centres on 4x4 HR blocks, NaN-mask mismatch 0.4% at edges), 62% of the bbox is outside the triangular ROI, depth_scale 0.523, no edge artefacts so no bbox. Only ~1.2% of cells exceed 0.15 m; the short pilot collapsed to dry (val CSI 0.01 vs bicubic 0.14). Host data configs are written as `configs/data/*.local.yaml` (gitignored) so the deploy checkout stays clean.
- **F5 sampling (user decision 2026-12-20).** Train with `data.sampling.min_wet_frac=0.05` (train-time patch sampling only; prepare is unaffected).

## Global Constraints

- Integration branch: local `flood-sr-pytorch` = remote `fsr/main` (`https://github.com/cyborgkid0110/flood-super-resolution`). Devs work in their own Orca worktree branched from `flood-sr-pytorch`. Only the orchestrator commits, after tester + orchestrator approval.
- Project root: `<repo>/flood-sr`. Python env on the laptop: WSL `~/.venvs/flood-sr`; on homeserver: `~/miniforge3/envs/flood-sr/bin/python` (torch 2.14.1+cu126). Never create another env.
- Test command: `python -m pytest -o addopts= -q` from `flood-sr/`. Full suite must stay green (416 passed at `f20c670`), on GPU and on CPU-only machines.
- No hard-coded paths or hyperparameters: YAML config or CLI override.
- Comments minimal, one line, English.
- homeserver: reach with `ssh -o BatchMode=yes homeserver` only; never read ssh keys/config; no sudo.

## File map

| File | Task |
|---|---|
| `floodsr/engine/amp.py` (new), `floodsr/engine/trainer.py`, `floodsr/engine/inference.py`, `configs/base.yaml` | F1 |
| `tests/test_amp.py` (new) | F1 |
| `scripts/make_dflowfm_config.py` (new), `configs/data/houston_sub1.yaml` (generated), `.gitignore` | F2 |
| `tests/test_make_dflowfm_config.py` (new) | F2 |
| `.github/workflows/ci.yml`, `.github/workflows/deploy.yml`, `scripts/install_runner.sh`, `scripts/smoke.sh` (new) | F3 |
| `README.md` (Production CI/CD) | F3 |

## Execution waves

- Wave 1 (done) covered F1 and F3.
- Wave 2 (done) covered F2 against the published event schema.
- Wave 3 (after the first coarse+fine event pair finishes on the host): F4 pilot.
- Wave 4 (after all runs are done): F5 full prepare, train, evaluate.

### Task F1: AMP dtype by real hardware support

V100 reports `torch.cuda.is_bf16_supported() == True` through emulation, so F1 checks compute capability directly.
- `floodsr/engine/amp.py`: `amp_dtype(device: torch.device, setting: str) -> torch.dtype | None`. `setting` in `{auto, bf16, fp16, off}`. `auto`: CPU -> None; CUDA with compute capability >= 8.0 -> bf16; else fp16. `bf16` on a GPU below 8.0 -> `UsageError`. Unknown setting -> `UsageError`.
- `configs/base.yaml` uses `system.amp_dtype: auto`. Set `system.amp_dtype=off` to disable AMP.
- Trainer and inference use `amp_dtype`; GradScaler only for fp16.
- Tests (write first): capability 7.0 -> fp16, 8.0 -> bf16, CPU -> None, explicit bf16 on 7.0 -> error (monkeypatch `torch.cuda.get_device_capability`).
- Host check: `python main.py train model=edsr data=<tiny> train.epochs=1 ...` on homeserver logs fp16 + GradScaler.

### Task F2: D-Flow FM data config generator

- `scripts/make_dflowfm_config.py --events <events.yaml> --runs <runs root> --name houston_sub1 --dx-hr 4 --scale 4 --crs EPSG:32140 [--bbox x0 y0 x1 y1] [--out configs/data/houston_sub1.yaml]`.
- Reads the event catalogue (schema from the hydraulics plan), keeps events whose fine and coarse runs are both `done` in `campaign_state.json`, writes a data config in the shape of `configs/data/dflowfm_example.yaml` with `events[].{name, hr, lr, split}`, `split.mode: by_event`. The generator checks the catalogue hash, split counts, output maps and validation files. `--allow-missing` skips incomplete or unvalidated pairs and lists them on stderr. Unknown splits still fail.
- Set `paths.prepared_dir=data` on the CLI for prepared output.
- Tests with a tmp events.yaml + fake state file.

### Task F3: CI/CD

- `ci.yml`: on `push` and `pull_request`; `ubuntu-latest`; Python 3.12; pip cache; torch CPU wheel (`--index-url https://download.pytorch.org/whl/cpu`) + `requirements.txt`; `pytest -o addopts= -q` in `flood-sr/`. Any test that needs CUDA must skip without it (fix such tests if found).
- `deploy.yml` requires a private repo and successful CI for a push to `main` (`workflow_run`) or manual dispatch on `main` (reusable CI). The `[self-hosted, linux, homeserver]` runner uses concurrency group `deploy-homeserver`. It refuses a dirty `$DEPLOY_DIR` (default `~/Documents/workspace/github/flood-sr`), skips deployment if `main` has moved, checks out the tested SHA detached, installs changed requirements and runs `scripts/smoke.sh`.
- `scripts/smoke.sh`: prints torch/CUDA/arch, asserts `sm_70` support on the GPU it finds, runs a 1-epoch tiny train on synthetic data on CUDA, runs `pytest -o addopts= -q -x`.
- `scripts/install_runner.sh <repo-url> <registration-token> [labels]` installs the runner in `~/actions-runner` with the `homeserver` label and starts `flood-sr-runner.service` under `systemd --user`. The README covers `loginctl enable-linger`.
- README: CI/CD section with the user steps (make repo private, Settings -> Actions -> Runners -> New self-hosted runner token, run `install_runner.sh`), and the security rule (self-hosted runner never runs PR code).
- Proof: `actionlint` clean (run via docker `rhysd/actionlint` or the binary), `bash -n` on scripts, `smoke.sh` run on homeserver by hand passes.

### Task F4: pilot (ops, orchestrator + tester)

Generate a pilot config with `--allow-missing --out configs/data/houston_sub1.yaml` as pairs finish. Once it includes train and val events, run `prepare`, train a small EDSR for a few epochs on V100 and run `validate`. Check HR/LR alignment figures, depth_scale, NaN masks, ROI-edge artefacts; choose `bbox` if edges are bad.

### Task F5: full training (ops)

Regenerate the config without `--allow-missing` and prepare all 39 pairs. Train ResUNet, EDSR, RCAN with paper hyper-parameters on V100 (batch size and workers chosen by a short sweep, via CLI). Run detached (`nohup` + log) one model at a time. `validate split=val` and `validate split=test`. Report a table like the paper's Table 1 (PSNR, SSIM, RMSE, CSI, recall by depth class, vs bicubic) per split.

## Review Focus

- AMP: fp16 on V100 with GradScaler; no bf16 emulation.
- Deploy never runs untrusted code; deploy is idempotent and refuses a dirty checkout.
- Generated data config is reproducible from `events.yaml` + state; splits match the catalogue exactly.
