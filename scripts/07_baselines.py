"""Non-deep baselines with grouped 5-fold CV on train+val (the test split is never used).

Usage (from the repo root):
    python scripts/07_baselines.py

Needs splits/split_v1.csv (04), features/pk.csv (06) and notes/metadata.csv (02).
Writes results/baselines.md (markdown tables, ready for the README).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import PredefinedSplit, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rockclass.evaluate import evaluate, group_bootstrap_ci, macro_f1, per_class_recall_ci
from rockclass.utils import load_config

COLOR_COLS = ["r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std", "s_mean", "v_mean"]
META_COLS = ["width", "height", "file_bytes", "jpeg_q_mean"]
RES_COLS = ["width", "height"]
C_GRID = np.logspace(-3, 3, 13)
INPUTS = [Path("splits/split_v1.csv"), Path("features/pk.csv"), Path("notes/metadata.csv")]


def logreg(C):
    """Logistic regression with inverse regularization strength C.

    scikit-learn >= 1.10 replaces C with alpha = 1/C (same model); older versions only know C.
    """
    try:
        clf = LogisticRegression(alpha=1 / C, class_weight="balanced", max_iter=5000)
    except TypeError:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
    return make_pipeline(StandardScaler(), clf)


def load_pool():
    missing = [str(p) for p in INPUTS if not p.exists()]
    if missing:
        sys.exit(f"Missing inputs {missing}: run scripts 02, 04 and 06 first.")
    split = pd.read_csv(INPUTS[0])
    F = pd.read_csv(INPUTS[1])
    meta = pd.read_csv(INPUTS[2], usecols=["relpath", "file_bytes", "jpeg_q_mean"] + COLOR_COLS)
    pool = split.merge(F, on="relpath").merge(meta, on="relpath")
    pool = pool[pool["split"].isin(["train", "val"])].reset_index(drop=True)
    if (pool["fold"] < 0).any():
        sys.exit("Some train/val rows have no CV fold: rerun scripts/04_make_splits.py.")
    return pool


def main():
    cfg = load_config()
    seed = cfg["seed"]
    classes = sorted(cfg["classes"])
    pool = load_pool()

    y = pool["label"].to_numpy()
    folds = pool["fold"].to_numpy()
    groups = pool["group"].to_numpy()
    pk_cols = [c for c in pool.columns if c.startswith("pk_")]
    print(f"Pool: {len(pool)} images, {pool['group'].nunique()} sections, "
          f"{len(np.unique(folds))} folds, {len(pk_cols)} P(k) features")

    results, preds = [], {}

    def run(name, model, cols, mask=None):
        m = np.ones(len(pool), dtype=bool) if mask is None else mask
        r, oof = evaluate(name, model, pool.loc[m, cols], y[m], folds[m])
        lo, hi = group_bootstrap_ci(y[m], oof, groups[m], macro_f1, seed=seed)
        r["n_images"] = int(m.sum())
        r["f1_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        results.append(r)
        preds[name] = oof
        print(f"  done: {name}")

    run("majority", DummyClassifier(strategy="most_frequent"), pk_cols)

    scores = {C: evaluate("lr", logreg(C), pool[pk_cols], y, folds)[0]["macro_f1"]
              for C in C_GRID}
    best_C = max(scores, key=scores.get)
    if best_C in (C_GRID[0], C_GRID[-1]):
        print(f"  WARNING: best C={best_C:.3g} is at the edge of the search grid")
    print("  logreg C search (macro-F1):", {f"{C:.3g}": round(s, 3) for C, s in scores.items()})
    run(f"logreg P(k) (C={best_C:.3g})", logreg(best_C), pk_cols)

    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                         class_weight="balanced", random_state=seed)
    run("HGB P(k)", hgb, pk_cols)
    run("HGB P(k)+color", hgb, pk_cols + COLOR_COLS)
    run("HGB metadata only", hgb, META_COLS)
    run("HGB resolution only", hgb, RES_COLS)
    run("HGB color only", hgb, COLOR_COLS)

    # Camera-controlled check: the same model on the low-resolution camera's images only.
    low_res = (pool["width"] == 1280).to_numpy()
    run(f"logreg P(k), 1280x1024 only (C={best_C:.3g})", logreg(best_C), pk_cols, mask=low_res)

    # How well do the P(k) features identify the camera? (1.0 = perfectly)
    cam = (pool["width"] > 1280).astype(int).to_numpy()
    cam_pred = cross_val_predict(logreg(best_C), pool[pk_cols], cam, cv=PredefinedSplit(folds))
    cam_line = f"camera (high- vs low-res) predictable from P(k): balanced accuracy {balanced_accuracy_score(cam, cam_pred):.3f}"
    print("  " + cam_line)

    table = pd.DataFrame(results).round(3)
    print("\n" + table.to_markdown(index=False))

    lr_name = results[1]["model"]
    recall = per_class_recall_ci(y, preds[lr_name], groups, classes, seed=seed).round(3)
    print(f"\nPer-class recall, {lr_name}:\n" + recall.to_markdown(index=False))

    naive = cross_val_predict(logreg(best_C), pool[pk_cols], y,
                              cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    gap = (f"image-level split macro-F1: {macro_f1(y, naive):.3f} "
           f"vs grouped: {results[1]['macro_f1']:.3f}")
    print("\n" + gap + "\n" + cam_line)

    Path("results").mkdir(exist_ok=True)
    with open("results/baselines.md", "w", encoding="utf-8") as f:
        f.write("## Baselines (grouped 5-fold CV on train+val)\n\n")
        f.write(table.to_markdown(index=False) + "\n\n")
        f.write(f"### Per-class recall, {lr_name}\n\n" + recall.to_markdown(index=False) + "\n\n")
        f.write(gap + "\n\n" + cam_line + "\n")
    print("\nWrote results/baselines.md")


if __name__ == "__main__":
    main()