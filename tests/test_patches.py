import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from rockclass.data.patches import (EvalPatchDataset, TrainPatchDataset, collate_train,
                                    grid_positions, patch_std)

MEAN, STD = [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]


@pytest.fixture
def images(tmp_path):
    """Three textured 200x160 images plus one uniform (empty) image."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(4):
        arr = rng.integers(0, 255, (160, 200, 3), dtype=np.uint8) if i < 3 else np.full((160, 200, 3), 40, np.uint8)
        Image.fromarray(arr).save(tmp_path / f"img{i}.png")
        rows.append({"relpath": f"img{i}.png", "label": i % 3, "section_id": f"s{i}"})
    return tmp_path, pd.DataFrame(rows)


def test_grid_is_deterministic_and_inside_image():
    a, b = grid_positions(500, 300, 128, 128), grid_positions(500, 300, 128, 128)
    assert a == b and len(a) == 3 * 2
    assert all(0 <= x <= 500 - 128 and 0 <= y <= 300 - 128 for x, y in a)
    assert grid_positions(100, 300, 128, 128) == []          # too small -> no patches


def test_patch_std_separates_texture_from_uniform():
    flat = Image.new("RGB", (64, 64), (90, 90, 90))
    noisy = Image.fromarray(np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    assert patch_std(flat) == 0 and patch_std(noisy) > 0.1


def test_train_patches_shape_dtype(images):
    d, df = images
    ds = TrainPatchDataset(df, d, size=64, k=4, empty_thresh=0.02, aug_mode="geo_photo", mean=MEAN, std=STD)
    x, y = collate_train([ds[0], ds[1]])
    assert x.shape == (8, 3, 64, 64) and x.dtype == torch.float32
    assert y.tolist() == [0] * 4 + [1] * 4


def test_eval_drops_empty_but_keeps_every_image(images):
    d, df = images
    ds = EvalPatchDataset(df, d, size=64, stride=64, empty_thresh=0.02, mean=MEAN, std=STD)
    assert [len(p) for p in ds.positions[:3]] == [6, 6, 6]   # 3 x 2 grid per textured image
    assert len(ds.positions[3]) == 1 and ds.n_fallback == 1  # empty image keeps one patch
    x1, _, _ = ds[0]
    x2, _, _ = ds[0]
    assert torch.equal(x1, x2)                               # evaluation is deterministic
