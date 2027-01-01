import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def assign_folds(labels, groups, n_splits=5, seed=0):
    """Return a fold number per item, balancing labels and never splitting a group."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    folds = np.full(len(labels), -1)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, test) in enumerate(cv.split(np.zeros(len(labels)), labels, groups)):
        folds[test] = k
    return folds
