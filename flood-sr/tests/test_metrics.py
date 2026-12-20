import numpy as np
import pytest
import torch
from skimage.metrics import structural_similarity

from floodsr.losses import masked_l1
from floodsr import metrics
import metrics_oracle
from metrics_test_api import class_recall, compute_metrics, csi, depth_confusion, psnr, rmse, ssim


@pytest.mark.parametrize("height,width,channels", [(3, 3, 3), (7, 7, 1), (8, 11, 3), (256, 256, 1)])
def test_batched_metrics_match_numpy_oracle(height, width, channels):
    rng = np.random.default_rng(12)
    shape = (6, channels, height, width)
    if height == 256:
        lr = torch.from_numpy(rng.uniform(0, 1, (6, channels, 64, 64)).astype(np.float32))
        pred = torch.nn.functional.interpolate(lr, scale_factor=4, mode="bicubic", align_corners=False).numpy()
    else:
        pred = rng.uniform(0, 1, shape).astype(np.float32)
    target = rng.uniform(0, 1, shape).astype(np.float32)
    mask = rng.random((6, 1, height, width)) > 0.15
    mask[0, :, 0] = mask[0, :, -1] = False
    mask[0, :, :, 0] = mask[0, :, :, -1] = False
    mask[1] = False
    mask[2:] = True
    pred[2] = target[2] = 0
    pred[3] = 0.9
    target[3] = 0.91
    pred[4, :, 0, :3] = np.array([0.15, 0.30, np.nextafter(np.float32(0.30), np.float32(1))])
    target[4] = pred[4]
    pred[~np.broadcast_to(mask, shape)] = target[~np.broadcast_to(mask, shape)] = np.nan
    options = dict(data_range=1.0, physical=True, wet_threshold=0.15, bounds=(0.15, 0.30))
    tensors = tuple(torch.from_numpy(x) for x in (pred, target, mask))
    actual = metrics.compute_metrics(*tensors, **options)
    confusion = metrics.depth_confusion(*tensors)
    for i in range(len(pred)):
        expected = metrics_oracle.compute_metrics(pred[i], target[i], mask[i], **options)
        np.testing.assert_allclose(actual["ssim"][i], expected["ssim"], rtol=0, atol=1e-5)
        np.testing.assert_allclose(actual["psnr"][i], expected["psnr"], rtol=0, atol=1e-4)
        np.testing.assert_allclose(actual["rmse"][i], expected["rmse"], rtol=1e-6, atol=0)
        for name in ("csi", "recall_non", "recall_mild", "recall_severe"):
            np.testing.assert_equal(actual[name][i].item(), expected[name])
        np.testing.assert_array_equal(confusion[i], metrics_oracle.depth_confusion(pred[i], target[i], mask[i]))


def test_psnr_known():
    pred = np.full((1, 3, 3), 0.1, dtype=np.float32)
    target = np.zeros_like(pred)
    mask = np.ones_like(pred, dtype=bool)
    assert psnr(pred, target, mask, data_range=1.0) == pytest.approx(20.0, abs=1e-6)
    assert psnr(target, target, mask, data_range=1.0) == float("inf")


def test_metrics_ignore_masked():
    target = np.zeros((3, 5, 5), dtype=np.float32)
    pred = target.copy()
    pred[:, 1, 2] = [0.1, 0.2, 0.4]
    mask = np.ones((1, 5, 5), dtype=bool)
    mask[0, 2, 2] = False
    mask[0, 4, 4] = False
    dirty = pred.copy()
    dirty[:, 2, 2] = 1e6
    dirty[:, 4, 4] = np.nan

    assert rmse(dirty, target, mask) == rmse(pred, target, mask)
    assert psnr(dirty, target, mask, 1.0) == psnr(pred, target, mask, 1.0)
    assert csi(dirty, target, mask, 0.15) == csi(pred, target, mask, 0.15)
    np.testing.assert_array_equal(
        depth_confusion(dirty, target, mask), depth_confusion(pred, target, mask)
    )
    expected = [
        structural_similarity(p, t, win_size=5, data_range=1.0, full=True)[1][mask[0]].mean()
        for p, t in zip(pred, target)
    ]
    assert ssim(dirty, target, mask, 1.0) == pytest.approx(np.mean(expected))


@pytest.mark.parametrize("dtype", [np.uint8, np.int64, np.float32])
def test_metrics_numeric_mask_matches_bool(dtype):
    target = np.array([[[0.0, 0.2, 0.4], [0.4, 0.2, 0.0], [0.0, 0.2, 0.4]]])
    pred = target + 0.04
    pred[0, 0, 0] = np.nan
    mask = np.ones_like(target, dtype=bool)
    mask[0, 0, 0] = False
    options = dict(data_range=1.0, physical=True, wet_threshold=0.15, bounds=(0.15, 0.30))

    expected = compute_metrics(pred, target, mask, **options)
    assert compute_metrics(pred, target, mask.astype(dtype), **options) == expected


def test_ssim_two_pixel_axis():
    target = np.ones((1, 2, 4), dtype=np.float32)
    mask = np.ones_like(target, dtype=bool)
    assert ssim(target, target, mask, 1.0) == pytest.approx(1.0)


def test_csi_known():
    target = np.array([[[0.2, 0.2, 0, 0]]])
    pred = np.array([[[0.2, 0, 0.2, 0]]])
    mask = np.ones_like(target, dtype=bool)
    assert csi(pred, target, mask, threshold=0.15) == pytest.approx(1 / 3)
    dry = np.zeros_like(target)
    assert np.isnan(csi(dry, dry, mask, threshold=0.15))


def test_confusion_classes():
    depths = np.array([[[0.1, 0.2, 0.5]]], dtype=np.float32)
    mask = np.ones_like(depths, dtype=bool)
    conf = depth_confusion(depths, depths, mask)
    np.testing.assert_array_equal(conf, np.eye(3, dtype=int))
    np.testing.assert_array_equal(class_recall(conf), np.ones(3))


def test_confusion_rows_and_class_boundaries():
    target = np.array([[[0.10, 0.15, 0.30]]], dtype=np.float32)
    pred = np.array([[[0.20, 0.10, 0.31]]], dtype=np.float32)
    mask = np.ones_like(target, dtype=bool)
    conf = depth_confusion(pred, target, mask)
    np.testing.assert_array_equal(conf, [[0, 1, 0], [1, 0, 1], [0, 0, 0]])
    np.testing.assert_array_equal(class_recall(conf), [0.0, 0.0, np.nan])


def test_masked_l1_grad():
    pred = torch.full((1, 2, 3, 4), float("nan"), requires_grad=True)
    target = torch.zeros_like(pred)
    mask = torch.zeros((1, 1, 3, 4), dtype=torch.bool)
    loss = masked_l1(pred, target, mask)
    assert loss.item() == 0.0
    loss.backward()
    torch.testing.assert_close(pred.grad, torch.zeros_like(pred))


def test_masked_l1_averages_valid_channels():
    pred = torch.tensor([[[[1.0, 8.0]], [[3.0, 4.0]]]], requires_grad=True)
    target = torch.tensor([[[[0.0, float("nan")]], [[0.0, float("nan")]]]])
    mask = torch.tensor([[[[True, False]]]])
    loss = masked_l1(pred, target, mask)
    assert loss.item() == 2.0
    loss.backward()
    torch.testing.assert_close(pred.grad, torch.tensor([[[[0.5, 0.0]], [[0.5, 0.0]]]]))


def test_compute_metrics_png_mode():
    image = np.zeros((3, 5, 5), dtype=np.float32)
    mask = np.ones((1, 5, 5), dtype=bool)
    result = compute_metrics(
        image, image, mask, data_range=1.0, physical=False, wet_threshold=0.15,
        bounds=(0.15, 0.30),
    )
    assert set(result) == {"psnr", "ssim"}


def test_compute_metrics_physical_mode():
    target = np.array([[[0.1, 0.3, 0.5]]])
    pred = np.array([[[0.1, 0.3, 0.3]]])
    mask = np.ones_like(target, dtype=bool)
    result = compute_metrics(
        pred, target, mask, data_range=2.0, physical=True, wet_threshold=0.4,
        bounds=(0.2, 0.4),
    )
    assert set(result) == {
        "psnr", "ssim", "rmse", "csi", "recall_non", "recall_mild", "recall_severe"
    }
    assert result["rmse"] == pytest.approx(0.2 / np.sqrt(3))
    assert result["psnr"] == pytest.approx(10 * np.log10(300))
    assert result["csi"] == 0.0
    assert result["recall_non"] == result["recall_mild"] == 1.0
    assert result["recall_severe"] == 0.0


def test_metrics_empty_mask():
    depth = np.full((1, 3, 3), np.nan)
    mask = np.zeros_like(depth, dtype=bool)
    result = compute_metrics(
        depth, depth, mask, data_range=1.0, physical=True, wet_threshold=0.15,
        bounds=(0.15, 0.30),
    )
    assert all(np.isnan(value) for value in result.values())
    np.testing.assert_array_equal(depth_confusion(depth, depth, mask), np.zeros((3, 3)))
