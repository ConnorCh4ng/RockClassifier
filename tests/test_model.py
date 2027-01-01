import math

import torch
import torch.nn.functional as F

from rockclass.models import SmallCNN, count_params


def test_output_shape_any_patch_size():
    m = SmallCNN(widths=(8, 16, 32, 64)).eval()
    for size in (64, 96, 128):
        assert m(torch.randn(2, 3, size, size)).shape == (2, 3)


def test_param_count_is_logged_and_positive():
    n = count_params(SmallCNN())
    print(f"SmallCNN parameters: {n:,}")
    assert 100_000 < n < 5_000_000


def test_initial_loss_near_ln3():
    torch.manual_seed(0)
    m = SmallCNN(widths=(8, 16, 32, 64)).eval()
    loss = F.cross_entropy(m(torch.randn(16, 3, 64, 64)), torch.randint(0, 3, (16,))).item()
    assert abs(loss - math.log(3)) < 0.3
