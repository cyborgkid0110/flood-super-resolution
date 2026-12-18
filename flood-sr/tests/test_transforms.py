import numpy as np
import torch
import yaml

from floodsr.data.transforms import Normalizer


def test_normalizer_roundtrip_and_clamp():
    normalizer = Normalizer(kind="depth", scale=2.0)
    depth = np.array([0.0, 0.5, 3.0, np.nan], dtype=np.float32)
    scaled = normalizer.normalize(depth)
    np.testing.assert_array_equal(scaled, [0.0, 0.25, 1.5, np.nan])
    np.testing.assert_array_equal(normalizer.denormalize(scaled), depth)
    assert normalizer.denormalize(-0.1) == 0.0
    assert Normalizer.from_dict(normalizer.to_dict()) == normalizer


def test_normalizer_depth_preserves_torch_gradient():
    normalizer = Normalizer(kind="depth", scale=2.0)
    depth = torch.tensor([-0.25, 0.5], requires_grad=True)
    restored = normalizer.denormalize(normalizer.normalize(depth))
    torch.testing.assert_close(restored, torch.tensor([0.0, 0.5]))
    restored.sum().backward()
    torch.testing.assert_close(depth.grad, torch.tensor([0.0, 1.0]))


def test_normalizer_png_uses_scale():
    normalizer = Normalizer(kind="png", scale=255.0)
    pixels = np.array([0, 128, 255], dtype=np.uint8)
    scaled = normalizer.normalize(pixels)
    np.testing.assert_allclose(scaled, [0.0, 128 / 255, 1.0])
    np.testing.assert_allclose(normalizer.denormalize(scaled), pixels)


def test_normalizer_numpy_scale_serializes_to_yaml():
    scale = np.float32(2.5)
    normalizer = Normalizer(kind="depth", scale=scale)
    assert Normalizer.from_dict(yaml.safe_load(yaml.safe_dump(normalizer.to_dict()))) == normalizer
    assert type(Normalizer.from_dict({"kind": "depth", "scale": scale}).scale) is float
