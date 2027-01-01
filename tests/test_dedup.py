import pytest
from rockclass.data.dedup import group_items, hamming, near_duplicate_pairs


def test_hamming():
    assert hamming("ff00", "ff00") == 0
    assert hamming("ff00", "ff03") == 2


def test_near_duplicate_pairs_threshold_and_missing():
    hashes = ["0" * 16, None, "0" * 15 + "3", float("nan"), "f" * 16]
    assert near_duplicate_pairs(hashes, 1) == []
    assert near_duplicate_pairs(hashes, 2) == [(0, 2)]
    assert near_duplicate_pairs(hashes, 64) == [(0, 2), (0, 4), (2, 4)]


def test_group_items_is_transitive():
    g = group_items(5, [(0, 1), (1, 2)])
    assert g[0] == g[1] == g[2]
    assert len({g[0], g[3], g[4]}) == 3


def test_group_items_merges_base_groups_linked_by_a_pair():
    g = group_items(5, [(1, 2)], base_groups=["s1", "s1", "s2", "s2", "s3"])
    assert len(set(g[:4])) == 1 and g[4] != g[0]


def test_group_items_rejects_missing_base_groups():
    with pytest.raises(ValueError):
        group_items(2, [], base_groups=["s1", float("nan")])
