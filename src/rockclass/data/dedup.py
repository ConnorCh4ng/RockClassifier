import imagehash
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def hamming_matrix(hex_hashes):
    B = np.stack([imagehash.hex_to_hash(h).hash.flatten() for h in hex_hashes]).astype(np.float32)
    s = B.sum(axis=1)
    return s[:, None] + s[None, :] - 2 * B @ B.T


def near_pairs(Dp, Dd, t_p, t_d):
    near = (Dp <= t_p) | (Dd <= t_d)
    return np.argwhere(np.triu(near, k=1))


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]   # path compression
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def show_pair(raw_dir, path_a, path_b, title_a="", title_b=""):
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    for a, p, t in zip(ax, (path_a, path_b), (title_a, title_b)):
        a.imshow(Image.open(raw_dir / p).convert("RGB"))
        a.set_title(t, fontsize=8)
        a.axis("off")
    return fig