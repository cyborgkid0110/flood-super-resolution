import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from floodsr.data.transforms import Normalizer
from floodsr.losses import masked_l1
from metrics_test_api import (
    class_recall,
    compute_metrics,
    csi,
    depth_confusion,
    psnr,
    rmse,
    ssim,
)

_ACCEPTANCE_DIR = str(Path(__file__).resolve().parent)
if _ACCEPTANCE_DIR not in sys.path:
    sys.path.append(_ACCEPTANCE_DIR)
from helpers import polygon_mask, synthetic_depth_field


def test_metrics_no_top_level_skimage_import():
    out = subprocess.check_output(
        [sys.executable, "-c", "import sys, floodsr.metrics; print('skimage' in sys.modules)"],
        text=True,
    ).strip()
    assert out == "False"


def test_metrics_ignore_masked_nan_and_huge_values_on_synthetic_field():
    target_2d = synthetic_depth_field(32, 40, max_depth=1.5, dry_quantile=0.4, seed=11)
    mask_2d = polygon_mask(32, 40)
    rng = np.random.default_rng(12)
    noise = rng.normal(0.0, 0.04, size=target_2d.shape).astype(np.float32)
    clean_pred_2d = np.where(mask_2d, np.clip(target_2d + noise, 0.0, None), 0.0)
    clean_target_2d = np.where(mask_2d, target_2d, 0.0)

    dirty_pred_2d = clean_pred_2d.copy()
    dirty_target_2d = target_2d.copy()
    outside_idx = np.argwhere(~mask_2d)
    half = len(outside_idx) // 2
    for r, c in outside_idx[:half]:
        dirty_pred_2d[r, c] = 1e6
    for r, c in outside_idx[half:]:
        dirty_pred_2d[r, c] = np.nan

    mask = mask_2d[None, :, :]
    clean_res = compute_metrics(
        clean_pred_2d[None],
        clean_target_2d[None],
        mask,
        data_range=1.5,
        physical=True,
        wet_threshold=0.15,
        bounds=(0.15, 0.30),
    )
    dirty_res = compute_metrics(
        dirty_pred_2d[None],
        dirty_target_2d[None],
        mask,
        data_range=1.5,
        physical=True,
        wet_threshold=0.15,
        bounds=(0.15, 0.30),
    )
    for key in clean_res:
        assert dirty_res[key] == pytest.approx(clean_res[key], rel=1e-6, abs=1e-7)
    np.testing.assert_array_equal(
        depth_confusion(dirty_pred_2d[None], dirty_target_2d[None], mask),
        depth_confusion(clean_pred_2d[None], clean_target_2d[None], mask),
    )


@pytest.mark.parametrize("mask_dtype", [np.uint8, np.int64, np.float32])
def test_metrics_accept_numeric_zero_one_masks(mask_dtype):
    target = np.zeros((1, 8, 8), dtype=np.float32)
    target[0, 2:6, 2:6] = 0.25
    pred = target.copy()
    pred[0, 2:6, 2:6] = 0.35
    pred[0, 0, 0] = 1e6
    pred[0, 0, 1] = np.nan

    mask_bool = np.ones((1, 8, 8), dtype=bool)
    mask_bool[0, 0, 0] = False
    mask_bool[0, 0, 1] = False
    mask_num = mask_bool.astype(mask_dtype)

    ref = compute_metrics(
        pred, target, mask_bool, data_range=1.0, physical=True, wet_threshold=0.15, bounds=(0.15, 0.30)
    )
    got = compute_metrics(
        pred, target, mask_num, data_range=1.0, physical=True, wet_threshold=0.15, bounds=(0.15, 0.30)
    )
    for key in ref:
        assert got[key] == pytest.approx(ref[key], rel=1e-6, abs=1e-7, nan_ok=True)


def test_metrics_all_masked_input_returns_defined_results():
    pred = np.full((3, 8, 8), np.nan, dtype=np.float32)
    target = np.full((3, 8, 8), 1e6, dtype=np.float32)
    mask = np.zeros((1, 8, 8), dtype=bool)
    res = compute_metrics(
        pred, target, mask, data_range=1.0, physical=True, wet_threshold=0.15, bounds=(0.15, 0.30)
    )
    assert set(res) == {"psnr", "ssim", "rmse", "csi", "recall_non", "recall_mild", "recall_severe"}
    assert all(math.isnan(v) for v in res.values())
    conf = depth_confusion(pred, target, mask)
    np.testing.assert_array_equal(conf, np.zeros((3, 3), dtype=int))
    assert np.isnan(class_recall(conf)).all()


def test_csi_no_wet_and_boundary_cases():
    mask = np.ones((1, 2, 4), dtype=bool)
    mask[0, 0, 0] = False
    dry = np.full((1, 2, 4), 0.14, dtype=np.float32)
    dry_with_masked_wet = dry.copy()
    dry_with_masked_wet[0, 0, 0] = 2.0
    assert math.isnan(csi(dry_with_masked_wet, dry, mask, threshold=0.15))

    pred_fp = dry.copy()
    pred_fp[0, 1, 0] = 0.15
    assert csi(pred_fp, dry, mask, threshold=0.15) == 0.0
    assert csi(dry, pred_fp, mask, threshold=0.15) == 0.0
    assert csi(pred_fp, pred_fp, mask, threshold=0.15) == 1.0


@pytest.mark.parametrize("hw", [(1, 1), (2, 4), (5, 5), (8, 8)])
@pytest.mark.parametrize("channels", [1, 3])
def test_ssim_tiny_and_multichannel_images(hw, channels):
    h, w = hw
    rng = np.random.default_rng(100 + h * 10 + w + channels)
    target = rng.uniform(0.0, 1.0, size=(channels, h, w)).astype(np.float32)
    pred = np.clip(target + 0.05, 0.0, 1.0)
    mask = np.ones((1, h, w), dtype=bool)
    assert ssim(target, target, mask, data_range=1.0) == pytest.approx(1.0, abs=1e-6)
    score = ssim(pred, target, mask, data_range=1.0)
    assert np.isfinite(score)
    assert -1.0 <= score <= 1.0


def test_psnr_ssim_data_range_semantics_depth_metres_vs_normalized_png():
    depth_scale = 2.5
    target_m = synthetic_depth_field(24, 24, max_depth=depth_scale, seed=21)
    mask_2d = polygon_mask(24, 24)
    rng = np.random.default_rng(22)
    pred_m = np.where(mask_2d, np.clip(target_m + rng.normal(0, 0.08, target_m.shape), 0.0, None), np.nan).astype(
        np.float32
    )
    norm = Normalizer("depth", depth_scale)
    pred_norm = norm.normalize(pred_m)
    target_norm = norm.normalize(target_m)
    mask = mask_2d[None]

    assert psnr(pred_m[None], target_m[None], mask, data_range=depth_scale) == pytest.approx(
        psnr(pred_norm[None], target_norm[None], mask, data_range=1.0), rel=1e-6
    )
    assert ssim(pred_m[None], target_m[None], mask, data_range=depth_scale) == pytest.approx(
        ssim(pred_norm[None], target_norm[None], mask, data_range=1.0), rel=1e-6
    )

    png_res = compute_metrics(
        np.repeat(pred_norm[None], 3, axis=0),
        np.repeat(target_norm[None], 3, axis=0),
        mask,
        data_range=1.0,
        physical=False,
        wet_threshold=0.15,
        bounds=(0.15, 0.30),
    )
    assert set(png_res) == {"psnr", "ssim"}

    phys_res = compute_metrics(
        pred_m[None],
        target_m[None],
        mask,
        data_range=depth_scale,
        physical=True,
        wet_threshold=0.15,
        bounds=(0.15, 0.30),
    )
    assert set(phys_res) == {"psnr", "ssim", "rmse", "csi", "recall_non", "recall_mild", "recall_severe"}
    assert phys_res["rmse"] == pytest.approx(
        float(np.sqrt(np.mean((pred_m[mask_2d] - target_m[mask_2d]) ** 2))), rel=1e-6
    )


def test_masked_l1_gradient_and_amp_fp16():
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        pred = torch.tensor([[[[1.0, 50000.0]], [[3.0, -50000.0]]]], dtype=dtype, requires_grad=True)
        target = torch.tensor([[[[0.0, float("nan")]], [[0.0, 50000.0]]]], dtype=dtype)
        mask = torch.tensor([[[[1.0, 0.0]]]], dtype=torch.float32)
        loss = masked_l1(pred, target, mask)
        assert loss.dtype == torch.float32
        assert loss.item() == pytest.approx(2.0, abs=1e-3)
        loss.backward()
        torch.testing.assert_close(
            pred.grad.float(), torch.tensor([[[[0.5, 0.0]], [[0.5, 0.0]]]]), atol=1e-3, rtol=1e-3
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_masked_l1_cuda_amp_fp16_scaler_and_large_sum():
    # Sum over 4*3*256*256 = 786432 exceeds fp16 max (65504) if not accumulated in fp32.
    pred_big = torch.ones((4, 3, 256, 256), device="cuda", dtype=torch.float16, requires_grad=True)
    target_big = torch.zeros_like(pred_big)
    mask_big = torch.ones((4, 1, 256, 256), device="cuda", dtype=torch.bool)
    loss_big = masked_l1(pred_big, target_big, mask_big)
    assert loss_big.dtype == torch.float32
    assert loss_big.item() == pytest.approx(1.0, abs=1e-4)
    loss_big.backward()
    assert torch.isfinite(pred_big.grad).all()

    layer = torch.nn.Conv2d(1, 1, 3, padding=1).cuda()
    opt = torch.optim.Adam(layer.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")
    x = torch.randn(2, 1, 16, 16, device="cuda")
    y = torch.rand(2, 1, 16, 16, device="cuda")
    mask = torch.ones(2, 1, 16, 16, device="cuda", dtype=torch.float32)
    mask[:, :, :4, :4] = 0.0
    y[:, :, :4, :4] = float("nan")
    with torch.autocast("cuda", dtype=torch.float16):
        out = layer(x)
        loss = masked_l1(out, y, mask)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    assert torch.isfinite(loss).item()
    assert all(torch.isfinite(p.grad).all().item() for p in layer.parameters())


def test_normalizer_numpy_torch_clamp_and_yaml_roundtrip():
    field = synthetic_depth_field(16, 16, max_depth=2.0, seed=5)
    norm_d = Normalizer("depth", scale=2.0)

    scaled_np = norm_d.normalize(field)
    restored_np = norm_d.denormalize(scaled_np)
    np.testing.assert_allclose(restored_np, field, equal_nan=True, atol=1e-6)
    neg_np = np.array([-0.5, 0.0, 0.25, np.nan], dtype=np.float32)
    np.testing.assert_allclose(norm_d.denormalize(neg_np), [0.0, 0.0, 0.5, np.nan], equal_nan=True)

    t = torch.from_numpy(neg_np.copy()).requires_grad_(True)
    out_t = norm_d.denormalize(t)
    assert out_t[0].item() == 0.0
    assert out_t[2].item() == pytest.approx(0.5)
    assert torch.isnan(out_t[3]).item()

    norm_p = Normalizer("png", scale=255.0)
    assert norm_p.denormalize(np.array([-0.1], dtype=np.float32))[0] < 0.0

    # Numpy scalar scale (e.g. from np.percentile) must serialize cleanly to YAML.
    norm_np_scale = Normalizer("depth", scale=np.float32(2.5))
    dumped = yaml.safe_dump(norm_np_scale.to_dict())
    loaded = Normalizer.from_dict(yaml.safe_load(dumped))
    assert loaded.kind == "depth"
    assert loaded.scale == pytest.approx(2.5)
