#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python=${FLOOD_SR_PYTHON:-$HOME/miniforge3/envs/flood-sr/bin/python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
smoke_dir=$(mktemp -d)
trap 'rm -rf -- "$smoke_dir"' EXIT

"$python" -u - "$smoke_dir" <<'PY'
import sys
from pathlib import Path

import numpy as np
import torch

from floodsr.data.manifest import Manifest
from floodsr.io.png import write_png

print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is required for the production smoke test")
capability = torch.cuda.get_device_capability()
architecture = f"sm_{capability[0]}{capability[1]}"
supported = torch.cuda.get_arch_list()
print(f"GPU: {torch.cuda.get_device_name()} ({architecture}); build architectures: {supported}")
if architecture != "sm_70" or architecture not in supported:
    raise SystemExit("The smoke test requires an sm_70 GPU supported by this PyTorch build")

root = Path(sys.argv[1])
rng = np.random.default_rng(0)
splits = {}
for split in ("train", "val"):
    lr = rng.integers(0, 256, (3, 8, 8), dtype=np.uint8)
    lr_path, hr_path = root / f"{split}_lr.png", root / f"{split}_hr.png"
    write_png(lr_path, lr)
    write_png(hr_path, lr.repeat(2, axis=1).repeat(2, axis=2))
    splits[split] = [{"name": split, "lr": str(lr_path), "hr": str(hr_path)}]
Manifest(
    source="png", scale=2, channels=3, variables=["r", "g", "b"],
    normalizer={"kind": "png", "scale": 255.0}, splits=splits,
).save(root / "smoke" / "manifest.yaml")
PY

"$python" -u main.py train model=edsr data.name=smoke model.filters=8 model.n_resblocks=1 \
    "paths.prepared_dir=$smoke_dir" "paths.runs_dir=$smoke_dir/runs" \
    system.device=cuda system.amp_dtype=auto system.num_workers=0 \
    train.epochs=1 train.steps_per_epoch=1 train.batch_size=1

"$python" -m pytest -o addopts= -q -x
