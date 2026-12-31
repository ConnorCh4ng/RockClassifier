import torch
from rockclass.utils import set_seed

def test_set_seed_reproducible():
    set_seed(0); a = torch.randn(5)
    set_seed(0); b = torch.randn(5)
    assert torch.equal(a, b)