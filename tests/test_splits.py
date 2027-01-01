import numpy as np
import pandas as pd

from rockclass.data.splits import assign_folds, group_split, mark


def make_df(n_groups=60, per_group=5):
    """Fake dataset: 60 sections (20 per class), 5 images each."""
    classes = ["igneous", "metamorphic", "sedimentary"]
    rows = [{"group": f"g{g:03d}", "genetic": classes[g % 3]}
            for g in range(n_groups) for _ in range(per_group)]
    df = pd.DataFrame(rows)
    df["exclude_reason"] = ""
    return df


def test_group_split_keeps_groups_together_and_covers_classes():
    df = make_df()
    rest, test = group_split(df, n_splits=5, seed=0)
    assert not set(rest["group"]) & set(test["group"])          # no section in both
    assert len(rest) + len(test) == len(df)
    assert set(test["genetic"]) == set(df["genetic"])           # every class in the test part


def test_folds_keep_groups_together_and_cover_classes():
    df = make_df()
    pool = df["group"] < "g050"                                   # first 50 sections form the pool
    folds = assign_folds(df, pool, n_splits=5, seed=0)
    assert (folds[~pool] == -1).all() and (folds[pool] >= 0).all()
    assert (df[pool].assign(fold=folds[pool]).groupby("group")["fold"].nunique() == 1).all()
    for k in range(5):
        assert df.loc[folds == k, "genetic"].nunique() == 3


def test_same_seed_gives_same_folds():
    df = make_df()
    pool = pd.Series(True, index=df.index)
    a = assign_folds(df, pool, n_splits=5, seed=3)
    b = assign_folds(df, pool, n_splits=5, seed=3)
    assert a.equals(b)


def test_mark_keeps_the_first_reason():
    df = make_df(n_groups=3, per_group=1)
    mark(df, pd.Series([True, True, False]), "corrupt")
    mark(df, pd.Series([True, False, True]), "too_small")
    assert df["exclude_reason"].tolist() == ["corrupt", "corrupt", "too_small"]