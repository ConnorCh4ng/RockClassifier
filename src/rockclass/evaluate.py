"""Evaluation metrics: cross-validated scores and group-bootstrap confidence intervals."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import PredefinedSplit, cross_val_predict


def macro_f1(y, pred):
    return f1_score(y, pred, average="macro", zero_division=0)


def evaluate(name, model, X, y, folds):
    oof = cross_val_predict(model, X, y, cv=PredefinedSplit(folds))
    per_fold = [macro_f1(y[folds == k], oof[folds == k]) for k in np.unique(folds)]
    return {"model": name, "acc": accuracy_score(y, oof), "bal_acc": balanced_accuracy_score(y, oof),
            "macro_f1": macro_f1(y, oof), "f1_fold_sd": np.std(per_fold, ddof=1)}, oof


def group_bootstrap_ci(y, pred, groups, metric, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by_g = {g: np.flatnonzero(groups == g) for g in ug}
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([idx_by_g[g] for g in rng.choice(ug, size=len(ug))])
        vals.append(metric(y[idx], pred[idx]))
    return np.percentile(vals, [2.5, 97.5])


def per_class_recall_ci(y, pred, groups, class_names, n_boot=1000, seed=0):
    rows = []
    for c, name in enumerate(class_names):
        m = y == c
        lo, hi = group_bootstrap_ci(y[m], pred[m], groups[m], lambda a, b: (b == c).mean(), n_boot, seed)
        rows.append({"class": name, "recall": (pred[m] == c).mean(), "ci_lo": lo, "ci_hi": hi,
                     "n_images": int(m.sum()), "n_sections": len(np.unique(groups[m]))})
    return pd.DataFrame(rows)