import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def group_split(df, n_splits, seed, strat="genetic"):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    a, b = next(sgkf.split(df, df[strat], groups=df["group"]))
    return df.iloc[a], df.iloc[b]


def mark(df, mask, reason):
    m = mask & (df["exclude_reason"] == "")
    df.loc[m, "exclude_reason"] = reason


def assign_folds(df, pool_mask, n_splits, seed, strat="genetic"):
    folds = pd.Series(-1, index=df.index)
    pool = df[pool_mask]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, vi) in enumerate(sgkf.split(pool, pool[strat], groups=pool["group"])):
        folds.loc[pool.index[vi]] = k
    return folds