from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rockclass.eval.metrics import evaluate, group_bootstrap_ci, macro_f1, per_class_recall_ci
from rockclass.utils import load_config

COLOR_COLS = ["r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std", "s_mean", "v_mean"]
META_COLS = ["width", "height", "file_bytes", "jpeg_q_mean"]


def logreg(C):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def main():
    cfg = load_config()
    seed = cfg["seed"]
    classes = sorted(cfg["classes"])
    split = pd.read_csv("splits/split_v1.csv")
    F = pd.read_csv("features/pk.csv")
    meta = pd.read_csv("notes/metadata.csv",
                       usecols=["relpath", "file_bytes", "jpeg_q_mean"] + COLOR_COLS)
    pool = split.merge(F, on="relpath").merge(meta, on="relpath")
    pool = pool[pool["split"].isin(["train", "val"])].reset_index(drop=True)

    y = pool["label"].to_numpy()
    folds = pool["fold"].to_numpy()
    groups = pool["group"].to_numpy()
    pk_cols = [c for c in pool.columns if c.startswith("pk_")]

    results, preds = [], {}

    def run(name, model, cols):
        r, oof = evaluate(name, model, pool[cols], y, folds)
        lo, hi = group_bootstrap_ci(y, oof, groups, macro_f1, seed=seed)
        r["f1_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        results.append(r)
        preds[name] = oof

    run("majority", DummyClassifier(strategy="most_frequent"), pk_cols)

    scores = {C: evaluate("lr", logreg(C), pool[pk_cols], y, folds)[0]["macro_f1"]
              for C in np.logspace(-3, 2, 11)}
    best_C = max(scores, key=scores.get)
    run(f"logreg P(k) (C={best_C:.3g})", logreg(best_C), pk_cols)

    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                         class_weight="balanced", random_state=seed)
    run("HGB P(k)", hgb, pk_cols)
    run("HGB P(k)+color", hgb, pk_cols + COLOR_COLS)
    run("HGB metadata only", hgb, META_COLS)

    table = pd.DataFrame(results).round(3)
    print(table.to_markdown(index=False))

    lr_name = results[1]["model"]
    recall = per_class_recall_ci(y, preds[lr_name], groups, classes, seed=seed).round(3)
    print(recall.to_markdown(index=False))

    naive = cross_val_predict(logreg(best_C), pool[pk_cols], y,
                              cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    gap = (f"image-level split macro-F1: {macro_f1(y, naive):.3f} "
           f"vs grouped: {results[1]['macro_f1']:.3f}")
    print(gap)

    Path("results").mkdir(exist_ok=True)
    with open("results/baselines.md", "w", encoding="utf-8") as f:
        f.write(table.to_markdown(index=False) + "\n\n")
        f.write(recall.to_markdown(index=False) + "\n\n" + gap + "\n")


if __name__ == "__main__":
    main()