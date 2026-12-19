# Tester memory (flood-sr production phase)

## Environment
- Laptop WSL: `~/.venvs/flood-sr` (RTX 500 Ada 4 GB, sm_89); CPU-only via `CUDA_VISIBLE_DEVICES=`.
- Production host `homeserver`: `~/miniforge3/envs/flood-sr/bin/python` (torch 2.14.1+cu126, Tesla V100-SXM2 16 GB, sm_70, archs sm_50..sm_90), git 2.43.0, docker (`rhysd/actionlint:latest`), `systemd --user` OK (`Linger=no`).
- Always copy dev files to `~/tmp/tester-sr/<task>/` on homeserver and delete after; never touch `~/Documents/workspace/github/flood-sr`.
- Note: `flood-sr/tests/conftest.py` inserts its own parent into `sys.path[0]`; run QA acceptance tests against dev worktrees with `PYTHONPATH=<dev>/flood-sr python -m pytest --noconftest -o addopts= <test>`.

## Interfaces verified
- `floodsr/engine/amp.py` (F1, committed `8b6f0eb`, acceptance `eefe064`): `amp_dtype(device, setting)`, `autocast_ctx(device, dtype)`; single switch `system.amp_dtype: auto|bf16|fp16|off` (`auto` -> bf16 at cap >= 8.0 else fp16 + GradScaler; explicit bf16 < 8.0 or unknown -> `UsageError` exit 2).
- CI/CD (F3): `.github/workflows/{ci,deploy}.yml`, `.github/actionlint.yaml`, `flood-sr/scripts/{install_runner,smoke}.sh`, `flood-sr/README.md`, `flood-sr/tests/acceptance/test_task9_cli.py`.
  - `ci.yml`: CPU tests on `ubuntu-latest`, Python 3.12, CPU torch wheel, `pytest -o addopts= -q`.
  - `deploy.yml`: `workflow_run` (CI completed on `main`, `event == 'push'`, `conclusion == 'success'`, same repo, private repo) + `workflow_dispatch` on `main`; `runs-on: [self-hosted, linux, homeserver]`, `concurrency: deploy-homeserver` (`cancel-in-progress: false`), refuses dirty tree, fetches exact SHA with job token, runs `pip install -r requirements.txt` only on blob change, runs `smoke.sh`.
  - `install_runner.sh`: no-sudo user systemd unit using packaged `ExecStart=%h/actions-runner/bin/runsvc.sh` (verified `-rwxr-xr-x` in v2.339.1 tarball), BOM-aware `.runner` check (`utf-8-sig`), idempotent.
  - `smoke.sh`: checks CUDA `sm_70`, runs 1-epoch EDSR with `system.amp_dtype=auto`, runs `pytest -o addopts= -q -x`.

## Approved rounds
- **Round 1 — F1 (AMP dtype)**: **APPROVE**. WSL GPU 443 passed; V100 fp16+GradScaler verified; `test_taskf1_amp.py` 27/27 (GPU + V100), 26 passed/1 skipped (CPU). Merged at `8b6f0eb`/`eefe064`.
- **Round 1 — F3 (CI/CD)**: **CHANGES** (3 major: missing `./runsvc.sh`, BOM `.runner`, `actionlint` errors; 1 minor: `smoke.sh` `system.amp=true`).
- **Round 2 — F3 fix round 1 (rebased on `eefe064`)**: **APPROVE**. All 4 Round 1 findings fixed. Verified: `test_taskf3_cicd.py` 7/7 passed; `actionlint` 0 errors (2 files); `shellcheck` + `bash -n` clean; WSL GPU 470 passed; WSL CPU 460 passed / 10 skipped; homeserver V100 `smoke.sh` 470 passed with `torch.float16 (GradScaler)`. Non-blocking note: CRLF in `ci.yml`/`deploy.yml` working tree.

## Known risks / watch next round
- Next wave: F2 (`scripts/make_dflowfm_config.py`, `configs/data/houston_sub1.yaml`, `.gitignore` `data/`).
- `deploy.yml` uses `git fetch --depth=1` on existing checkout (creates `.git/shallow`); monitor first real deploy.
