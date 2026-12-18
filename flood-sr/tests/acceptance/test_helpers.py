import numpy as np
import pytest

from tests.acceptance.helpers import (
    block_mean_downsample,
    polygon_mask,
    synthetic_depth_field,
)


def test_synthetic_depth_field_has_wet_dry_and_nan_outside_polygon():
    field = synthetic_depth_field(32, 40, max_depth=1.2, dry_quantile=0.4, seed=7)
    mask = polygon_mask(32, 40)
    assert field.shape == (32, 40)
    assert field.dtype == np.float32
    assert np.array_equal(np.isnan(field), ~mask)
    assert (~mask).any() and mask.any()
    inside = field[mask]
    assert np.isfinite(inside).all()
    assert (inside == 0.0).any()
    assert (inside > 0.0).any()
    assert np.isclose(inside.max(), 1.2, atol=1e-6)
    assert (inside >= 0.0).all()


def test_synthetic_depth_field_custom_polygon_and_determinism():
    poly = [(4.0, 4.0), (12.0, 4.0), (12.0, 12.0), (4.0, 12.0)]
    a = synthetic_depth_field(16, 16, polygon=poly, seed=3)
    b = synthetic_depth_field(16, 16, polygon=poly, seed=3)
    c = synthetic_depth_field(16, 16, polygon=poly, seed=4)
    np.testing.assert_array_equal(a, b)
    assert np.isnan(a[:4, :]).all()
    assert np.isnan(a[12:, :]).all()
    assert np.isfinite(a[4:12, 4:12]).all()
    assert not np.allclose(a[4:12, 4:12], c[4:12, 4:12])


@pytest.mark.parametrize("scale", [1, 2, 3, 4, 6, 8])
def test_block_mean_downsample_any_integer_scale(scale):
    ny, nx = 3 * scale, 4 * scale
    lr_true = np.arange(12, dtype=np.float32).reshape(3, 4) * 0.25
    hr = np.repeat(np.repeat(lr_true, scale, axis=0), scale, axis=1)
    lr = block_mean_downsample(hr, scale)
    assert lr.shape == (3, 4)
    assert lr.dtype == np.float32
    np.testing.assert_allclose(lr, lr_true, rtol=1e-6, atol=1e-6)


def test_block_mean_downsample_preserves_leading_dims_and_handles_nans():
    hr = np.array(
        [
            [
                [1.0, 3.0, np.nan, np.nan],
                [5.0, np.nan, np.nan, np.nan],
                [2.0, 2.0, 4.0, 6.0],
                [2.0, 2.0, 8.0, 10.0],
            ]
        ],
        dtype=np.float32,
    )
    lr_any = block_mean_downsample(hr, 2, min_valid_frac=0.0)
    assert lr_any.shape == (1, 2, 2)
    assert np.isclose(lr_any[0, 0, 0], 3.0)
    assert np.isnan(lr_any[0, 0, 1])
    assert np.isclose(lr_any[0, 1, 0], 2.0)
    assert np.isclose(lr_any[0, 1, 1], 7.0)

    lr_full = block_mean_downsample(hr, 2, min_valid_frac=1.0)
    assert np.isnan(lr_full[0, 0, 0])
    assert np.isnan(lr_full[0, 0, 1])
    assert np.isclose(lr_full[0, 1, 0], 2.0)
    assert np.isclose(lr_full[0, 1, 1], 7.0)


def test_block_mean_downsample_with_synthetic_field():
    hr = synthetic_depth_field(24, 36, seed=1)
    lr = block_mean_downsample(hr, 3)
    assert lr.shape == (8, 12)
    assert np.isnan(lr).any()
    assert np.isfinite(lr).any()
    assert (lr[np.isfinite(lr)] >= 0.0).all()


@pytest.mark.parametrize("bad_scale", [0, -2, 1.5, True])
def test_block_mean_downsample_rejects_bad_scale(bad_scale):
    with pytest.raises(ValueError, match="scale"):
        block_mean_downsample(np.zeros((8, 8), dtype=np.float32), bad_scale)


def test_block_mean_downsample_rejects_non_divisible_shape():
    with pytest.raises(ValueError, match="divisible"):
        block_mean_downsample(np.zeros((10, 12), dtype=np.float32), 4)
