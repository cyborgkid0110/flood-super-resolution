import numpy as np
import pytest

from floodsr.data.sampling import fixed_tiles, random_tile


def test_fixed_tiles_cover():
    tiles = fixed_tiles(100, 70, 32)
    covered = np.zeros((100, 70), dtype=bool)
    for y0, x0 in tiles:
        assert 0 <= y0 and y0 + 32 <= 100
        assert 0 <= x0 and x0 + 32 <= 70
        covered[y0 : y0 + 32, x0 : x0 + 32] = True
    assert covered.all()
    assert len(set(tiles)) == len(tiles)


def test_fixed_tiles_exact_multiple_and_whole():
    assert fixed_tiles(64, 64, 32) == [(0, 0), (0, 32), (32, 0), (32, 32)]
    assert fixed_tiles(32, 32, 32) == [(0, 0)]


def test_fixed_tiles_patch_larger_than_image():
    with pytest.raises(ValueError):
        fixed_tiles(16, 64, 32)


def test_random_tile_respects_valid_frac():
    valid = np.zeros((100, 100), dtype=bool)
    valid[40:60, 40:60] = True
    rng = np.random.default_rng(0)
    for _ in range(200):
        tile = random_tile(rng, valid, 16, 0.9)
        assert tile is not None
        y0, x0 = tile
        assert valid[y0 : y0 + 16, x0 : x0 + 16].mean() >= 0.9


def test_random_tile_all_invalid_returns_none():
    rng = np.random.default_rng(0)
    assert random_tile(rng, np.zeros((50, 50), dtype=bool), 16, 0.0) is None
    assert random_tile(rng, np.zeros((50, 50), dtype=bool), 16, 0.5) is None


def test_random_tile_min_wet():
    valid = np.ones((64, 64), dtype=bool)
    wet = np.zeros((64, 64), dtype=bool)
    wet[:16, :16] = True
    rng = np.random.default_rng(1)
    for _ in range(100):
        tile = random_tile(rng, valid, 16, 0.5, wet_lr=wet, min_wet_frac=0.5)
        assert tile is not None
        y0, x0 = tile
        assert wet[y0 : y0 + 16, x0 : x0 + 16].mean() >= 0.5


def test_random_tile_no_wet_returns_none():
    valid = np.ones((32, 32), dtype=bool)
    wet = np.zeros((32, 32), dtype=bool)
    rng = np.random.default_rng(1)
    assert random_tile(rng, valid, 16, 0.5, wet_lr=wet, min_wet_frac=0.1) is None


def test_random_tile_deterministic_and_in_bounds():
    valid = np.ones((40, 30), dtype=bool)
    a = [random_tile(np.random.default_rng(5), valid, 16, 1.0) for _ in range(3)]
    assert a[0] == a[1] == a[2]
    rng = np.random.default_rng(2)
    for _ in range(100):
        y0, x0 = random_tile(rng, valid, 16, 1.0)
        assert 0 <= y0 <= 40 - 16 and 0 <= x0 <= 30 - 16
