# Flood SR acceptance notes

## Architecture

- `main.py` will expose `prepare`, `train`, `validate`, and `infer`.
- OmegaConf layers base YAML, named model and data YAML under their respective
  keys, then CLI dotlist overrides. Registry names select models, preparers and
  datasets.
- Preparation pairs PNGs by name or merges MPI UGRID input, removes ghost
  faces, aligns HR/LR times and grids, and writes a split manifest.
- Canonical `grid.nc` uses `(time,y,x)`, square cells, ascending x, descending y,
  CRS, and NaN outside the domain. Frames stream to disk and workers read tiles.
- PNG I/O yields channel-first RGB uint8. Optional LUT converts RGB and depth.
- Datasets return `lr`, `hr`, `mask`, `meta` and expose model and normalization
  metadata. Training samples valid and wet tiles. Validation is deterministic.
- Models take only tensors. ResUNet supports integer scales ≥ 2 and declares
  an input multiple of `2**depth`; EDSR and RCAN use PixelShuffle factors
  of 2 and 3 and declare a multiple of 1. Models cannot import I/O or data.
  I/O cannot import torch. The engine uses the public dataset/model contracts.
- Check scale, channels, patch size, and checkpoint metadata before compute.
  Train with masked L1 and AMP. Evaluate against bicubic. Tiled inference
  pads, crops, blends, restores the mask, and preserves timesteps from LR.

## Round 0 — CHANGES at `683fdac`

- Baseline 6 passed. Acceptance 4 passed, 2 failed on empty override keys.

## Round 1 — APPROVE after recheck on `fsr-t1-models`

- WSL developer suite 63 passed. Acceptance 46/46 across five runs. Shapes,
  diagnostics, imports, and fp16/bf16 CUDA passed. ResUNet returns FP32 after
  interpolation. Depth 4 needs a multiple of 16 for direct calls; pad/crop
  works. Architecture matches the spec at 4,430,979 parameters.

## Round 2 — merged

- Final acceptance 17/17 per coordinator. UTM precision, coordinates and
  times, NaNs, edge slices, worker reads, PNG modes, and Turbo passed.

## Round 5 — APPROVE after recheck on `fsr-t5-scale`

- Final acceptance 19/19. Verified scale inference, diagnostics, and bit-exact
  CPU output after CPU/CUDA saves. Compatibility rejects output-channel and
  `normalizer=` mismatches, and validation rejects float patch sizes.

## Round 6 — APPROVE after recheck on `fsr-t6-data`

- Portland prep: 1,000 pairs at ×4, 700/300, 89 LR extras, idempotent rerun.
- Acceptance 8/8. Original worker crashes cleared after closing parent
  handles. Developer, parent-read fork, and parent-read spawn each passed
  20/20 runs. Logs: `/tmp/floodsr-task6-recheck.ALtWkM/`.

## Round 8 — APPROVE after recheck on `fsr-t8-engine`

- Original developer suite 354 passed. Final acceptance 15/15, including
  the 100 dB cap and both resume comparisons. CPU resume from epoch 1 to 3
  matched metric rows except wall time and both checkpoint weight sets with
  zero workers and with two spawn workers.
- Portland RTX 500 Ada bf16, two epochs of five updates, batch 4, all 300 val:
  ResUNet F32 33.25 MiB, 16.55/7.16 s; EDSR F64 R16 209.25 MiB, 29.47/15.40 s.
- EDSR F64/R16, x4, tile 128, input 300², recommend overlap 32. At overlaps
  8/16/32 after five updates, tiled vs full RMSE was .00951/.00491/.00250.
  GPU and acceptance logs: `/tmp/floodsr-t8-qa.rSymTw/`.

## Round 9 — CHANGES after recheck on `fsr-t9-cli`

- Original developer suite 403 passed. Final acceptance 12/12, including
  an unexpected training RuntimeError that retains a traceback.
- Portland RCAN completed 2×5 GPU updates, 300 validation samples, and three
  PNG outputs. The fixed README `RUN` fails in a clean shell. Capturing the
  path printed by `train` fixes the workflow.
- Houston direct inference again kept EPSG:32140 and all 13 timesteps in
  a 2252×1926 grid at 4 m. README MiB, 4.43M parameters and grid registry
  documentation were corrected.

Run a tester file from the corresponding dev `flood-sr/` in WSL:
`PYTHONPATH=$PWD ~/.venvs/flood-sr/bin/python -m pytest --noconftest -q ../../fsr-qa-a/flood-sr/tests/acceptance/<file>`.
