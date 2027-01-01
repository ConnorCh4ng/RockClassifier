import imagehash
import numpy as np
from PIL import Image

from rockclass.data.dedup import UnionFind, hamming_matrix, near_pairs


def _hash(arr):
    return str(imagehash.phash(Image.fromarray(arr)))


def test_hamming_matrix_matches_imagehash():
    rng = np.random.default_rng(0)
    imgs = [rng.integers(0, 255, (64, 64), dtype=np.uint8) for _ in range(4)]
    hashes = [_hash(a) for a in imgs]
    D = hamming_matrix(hashes)
    assert D.shape == (4, 4) and np.allclose(np.diag(D), 0) and np.allclose(D, D.T)
    h = [imagehash.hex_to_hash(x) for x in hashes]
    assert D[0, 1] == h[0] - h[1]            # imagehash's own Hamming distance


def test_near_pairs_finds_a_copy():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 255, (64, 64), dtype=np.uint8)
    b = rng.integers(0, 255, (64, 64), dtype=np.uint8)
    hashes = [_hash(a), _hash(b), _hash(a)]  # image 2 is a copy of image 0
    D = hamming_matrix(hashes)
    pairs = {tuple(p) for p in near_pairs(D, D, 0, 0)}
    assert (0, 2) in pairs and (0, 1) not in pairs


def test_union_find_is_transitive():
    uf = UnionFind(["a", "b", "c", "d"])
    uf.union("a", "b")
    uf.union("b", "c")
    assert uf.find("a") == uf.find("c")
    assert uf.find("d") != uf.find("a")