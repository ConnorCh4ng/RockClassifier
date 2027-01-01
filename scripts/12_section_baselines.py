"""Fourier baselines at section level, on exactly the CNN's data: fit on train, score on val.

Usage (from the repo root):
    python scripts/12_section_baselines.py                 # P(k) from the original images (06)
    python scripts/12_section_baselines.py --processed     # P(k) recomputed on scale-normalized images

This is the comparison for the Milestone 2 gate. Section predictions average the
log-probabilities of a section's images, the same rule the CNN uses for its patches.
With --processed, it also reports how well P(k) still identifies the camera.
Writes results/section_baselines.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import PredefinedSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from rockclass.aggregate import aggregate_predictions
from rockclass.evaluate import macro_f1
from rockclass.features.power_spectrum import pk_features
from rockclass.utils import load_config

COLOR_COLS = ["r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std", "s_mean", "v_mean"]


def logreg(C):
    try:
        clf = LogisticRegression(alpha=1 / C, class_weight="balanced", max_iter=5000)
    except TypeError:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
    return make_pipeline(StandardScaler(), clf)


def processed_features(df, cfg):
    out = Path("features/pk_processed.csv")
    if out.exists():
        F = pd.read_csv(out)
        if set(df["relpath"]) <= set(F["relpath"]):
            return F
    pdir, S, nb = Path(cfg["scale"]["processed_dir"]), cfg["image"]["fit_size"], cfg["pk"]["n_bins"]
    proc = pd.read_csv("notes/processed.csv").set_index("relpath")
    rows, rels = [], []
    for r in tqdm(df["relpath"], desc="P(k) on processed images"):
        size = min(S, int(proc.loc[r, ["proc_width", "proc_height"]].min()))
        rows.append(pk_features(pdir / r, size, nb, 0.0))      # scale bar already removed
        rels.append(r)
    F = pd.DataFrame(rows, columns=[f"pk_{i:02d}" for i in range(nb)])
    F.insert(0, "relpath", rels)
    F.to_csv(out, index=False)
    return F


def section_score(model, Xtr, ytr, Xva, va):
    model.fit(Xtr, ytr)
    logp = np.log(np.clip(model.predict_proba(Xva), 1e-9, 1))
    img_pred = logp.argmax(1)
    sec = aggregate_predictions(logp, va["label"].to_numpy(), va["section_id"].to_numpy())
    return {"image_bal_acc": balanced_accuracy_score(va["label"], img_pred),
            "image_macro_f1": macro_f1(va["label"].to_numpy(), img_pred),
            "section_bal_acc": balanced_accuracy_score(sec["label"], sec["pred"]),
            "n_val_sections": len(sec)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    split = pd.read_csv("splits/split_v1.csv")
    kept = split[~split["excluded"] & split["split"].isin(["train", "val"])]
    F = processed_features(kept, cfg) if args.processed else pd.read_csv("features/pk.csv")
    meta = pd.read_csv("notes/metadata.csv", usecols=["relpath"] + COLOR_COLS)
    d = kept.merge(F, on="relpath").merge(meta, on="relpath")
    pk = [c for c in F.columns if c.startswith("pk_")]

    rows = []
    for modality in ["XPL", "all"]:
        sub = d if modality == "all" else d[d["modality"] == modality]
        tr = sub[sub["split"] == "train"].reset_index(drop=True)
        va = sub[sub["split"] == "val"].reset_index(drop=True)
        cv = PredefinedSplit(tr["fold"].to_numpy())          # choose C on train folds only
        Cs = np.logspace(-2, 3, 11)
        best_C = max(Cs, key=lambda C: macro_f1(tr["label"].to_numpy(),
                                                cross_val_predict(logreg(C), tr[pk], tr["label"], cv=cv)))
        models = {f"logreg P(k) (C={best_C:.3g})": (logreg(best_C), pk),
                  "HGB P(k)+color": (HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                     class_weight="balanced", random_state=cfg["seed"]), pk + COLOR_COLS)}
        for name, (model, cols) in models.items():
            r = section_score(model, tr[cols], tr["label"], va[cols], va)
            rows.append({"features": "processed" if args.processed else "original",
                         "modality": modality, "model": name, **{k: round(v, 3) if isinstance(v, float) else v
                                                                  for k, v in r.items()}})
    table = pd.DataFrame(rows)
    print(table.to_markdown(index=False))

    lines = [f"## Section-level baselines (train -> val), {rows[0]['features']} P(k)", "",
             table.to_markdown(index=False), ""]
    if args.processed:
        cam = (d["width"] > d["width"].min()).astype(int).to_numpy()
        pred = cross_val_predict(logreg(10.0), d[pk], cam, cv=PredefinedSplit(d["fold"].to_numpy()))
        line = f"camera predictable from processed P(k): balanced accuracy {balanced_accuracy_score(cam, pred):.3f}"
        print(line)
        lines.append(line)
    Path("results").mkdir(exist_ok=True)
    with open("results/section_baselines.md", "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n\n")


if __name__ == "__main__":
    main()
