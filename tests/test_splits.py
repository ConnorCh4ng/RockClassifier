import numpy as np
from rockclass.data.splits import assign_folds

CLASSES = ["igneous", "sedimentary", "metamorphic"]


def make_data():
    groups = np.repeat(np.arange(60), 5)
    return np.array(CLASSES)[groups % 3], groups


def test_groups_stay_together_and_classes_are_in_every_fold():
    labels, groups = make_data()
    folds = assign_folds(labels, groups, n_splits=5, seed=0)
    assert set(folds) == set(range(5))
    for g in np.unique(groups):
        assert len(set(folds[groups == g])) == 1
    for k in range(5):
        assert set(labels[folds == k]) == set(CLASSES)


def test_same_seed_gives_same_folds():
    labels, groups = make_data()
    a, b = assign_folds(labels, groups, seed=3), assign_folds(labels, groups, seed=3)
    assert (a == b).all()
