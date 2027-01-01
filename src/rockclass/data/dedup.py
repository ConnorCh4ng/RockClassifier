import numpy as np


def hamming(a, b):
    """Number of differing bits between two hex hash strings."""
    return (int(a, 16) ^ int(b, 16)).bit_count()


def near_duplicate_pairs(hashes, max_distance):
    """Index pairs (i, j), i < j, whose 64-bit hex hashes differ by <= max_distance bits.

    Missing hashes (None/NaN, from unreadable images) never match.
    """
    idx = [i for i, h in enumerate(hashes) if isinstance(h, str)]
    bits = np.array([int(h, 16) for h in hashes if isinstance(h, str)], dtype=np.uint64)
    pairs = []
    for k in range(len(idx)):
        close = np.flatnonzero(np.bitwise_count(bits[k + 1:] ^ bits[k]) <= max_distance)
        pairs.extend((idx[k], idx[k + 1 + int(m)]) for m in close)
    return pairs


def group_items(n, pairs, base_groups=None):
    """Union-find: return an integer group ID for each of n items.

    Items joined by a pair share a group. If base_groups (e.g. thin-section IDs) is
    given, items with the same base group are joined too.
    """
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)

    if base_groups is not None:
        base_groups = list(base_groups)
        if len(base_groups) != n:
            raise ValueError("base_groups must have one entry per item")
        if any(g is None or g != g for g in base_groups):
            raise ValueError("base_groups contains missing values")
        first = {}
        for i, g in enumerate(base_groups):
            union(i, first.setdefault(g, i))
    for i, j in pairs:
        union(i, j)
    return np.array([find(i) for i in range(n)], dtype=int)
