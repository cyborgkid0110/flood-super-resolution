import numpy as np
from PIL import Image

from floodsr.io.png import depth_to_rgb, read_png, rgb_to_depth, write_png


def test_png_rgba_dropped(tmp_path):
    rgba = np.zeros((12, 16, 4), dtype=np.uint8)
    rgba[..., 0] = 10
    rgba[..., 1] = 120
    rgba[..., 2] = 240
    rgba[..., 3] = 128
    path = tmp_path / "rgba.png"
    Image.fromarray(rgba, mode="RGBA").save(path)

    arr = read_png(path)
    assert arr.shape == (3, 12, 16)
    assert arr.dtype == np.uint8
    np.testing.assert_array_equal(arr[0], 10)
    np.testing.assert_array_equal(arr[1], 120)
    np.testing.assert_array_equal(arr[2], 240)


def test_png_write_read_roundtrip(tmp_path):
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(3, 10, 14), dtype=np.uint8)
    path = tmp_path / "nested" / "rgb.png"
    write_png(path, arr)
    got = read_png(path)
    assert got.shape == (3, 10, 14)
    assert got.dtype == np.uint8
    np.testing.assert_array_equal(got, arr)


def test_colormap_roundtrip():
    rng = np.random.default_rng(123)
    d = rng.uniform(0.0, 2.0, size=(1, 32, 40)).astype(np.float32)
    rgb = depth_to_rgb(d, "turbo", 0.0, 2.0)
    assert rgb.shape == (3, 32, 40)
    assert rgb.dtype == np.uint8

    recovered = rgb_to_depth(rgb, "turbo", 0.0, 2.0)
    assert recovered.shape == (1, 32, 40)
    assert recovered.dtype == np.float32
    assert np.max(np.abs(recovered - d)) <= 2.0 / 255.0 + 1e-6
