import torch
from torch.utils.data import DataLoader


def channel_stats(ds, batch_size=32, num_workers=4):
    s = torch.zeros(3, dtype=torch.float64)
    s2 = torch.zeros(3, dtype=torch.float64)
    n = 0
    for x, _ in DataLoader(ds, batch_size=batch_size, num_workers=num_workers):
        x = x.double()
        s += x.sum(dim=(0, 2, 3))
        s2 += (x ** 2).sum(dim=(0, 2, 3))
        n += x.numel() // 3
    mean = s / n
    return mean.tolist(), (s2 / n - mean ** 2).sqrt().tolist()