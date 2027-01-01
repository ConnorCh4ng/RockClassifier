"""Build splits/split_v1.csv: exclusions, groups, grouped train/val/test split and CV folds.

Usage (from the repo root):
    python scripts/04_make_splits.py

Reads notes/metadata.csv (from 02_inspect.py) and, if it exists,
notes/confirmed_dup_pairs.csv (from the notebook duplicate check).
Everything printed is also saved to notes/split_log.txt.
"""
import sys
from pathlib import Path

import pandas as pd

from rockclass.data.dedup import UnionFind
from rockclass.data.splits import assign_folds, group_split, mark
from rockclass.utils import load_config

OUT_PATH = Path("splits/split_v1.csv")
LOG_PATH = Path("notes/split_log.txt")
CONFIRMED = Path("notes/confirmed_dup_pairs.csv")

# Saved columns; optional ones are kept only if earlier scripts created them.
REQUIRED_COLS = ["relpath", "sha256", "section_id", "group", "genetic", "label",
                 "excluded", "exclude_reason", "split", "fold"]
OPTIONAL_COLS = ["rock_name", "rock_type", "type_num", "modality", "stage_angle",
                 "image_idx", "width", "height"]

_lines = []


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    _lines.append(text)


def stop(message):
    log("\nSTOPPED: " + message)
    LOG_PATH.write_text("\n".join(_lines), encoding="utf-8")
    sys.exit(1)


def apply_exclusions(m, cfg):
    """Give each excluded image exactly one reason: the first rule that applies."""
    m["exclude_reason"] = ""
    mark(m, ~m["ok"].astype(bool), "corrupt")
    mark(m, m[["width", "height"]].min(axis=1) < cfg["image"]["min_short_side"], "too_small")
    mark(m, m["modality"] == "XPL_gypsum", "gypsum_plate")


def build_groups(m):
    """Groups = thin sections, merged where a confirmed duplicate links two sections."""
    uf = UnionFind(m["section_id"].unique())
    n_pairs = 0
    if CONFIRMED.exists():
        pairs = pd.read_csv(CONFIRMED)
        by_path = m.set_index("relpath")
        for a, b in pairs[["relpath_a", "relpath_b"]].itertuples(index=False):
            missing = [p for p in (a, b) if p not in by_path.index]
            if missing:
                stop(f"{CONFIRMED} lists paths not in metadata: {missing}")
            if by_path.loc[a, "genetic"] != by_path.loc[b, "genetic"]:
                mark(m, m["relpath"].isin([a, b]), "label_conflict")
            else:
                uf.union(by_path.loc[a, "section_id"], by_path.loc[b, "section_id"])
            n_pairs += 1
        log(f"Confirmed duplicate pairs applied: {n_pairs}")
    else:
        log(f"No {CONFIRMED} found: groups are the thin sections as they are.")
    m["group"] = ["g%04d" % k for k in pd.factorize(m["section_id"].map(uf.find))[0]]


def make_split(m, cfg):
    seed = cfg["seed"]
    inc = m[~m["excluded"]]
    rest, test = group_split(inc, cfg["split"]["test_folds"], seed)
    train, val = group_split(rest, cfg["split"]["val_folds"], seed)
    m["split"] = "excluded"
    for name, part in (("train", train), ("val", val), ("test", test)):
        m.loc[part.index, "split"] = name
    m["label"] = m["genetic"].map({c: i for i, c in enumerate(sorted(cfg["classes"]))})
    m["fold"] = assign_folds(m, m["split"].isin(["train", "val"]), cfg["split"]["cv_folds"], seed)


def check_and_report(m, cfg):
    kept = m[~m["excluded"]]
    if not (kept.groupby("group")["split"].nunique() == 1).all():
        stop("a group appears in more than one split")
    if kept.groupby("sha256")["split"].nunique().max() != 1:
        stop("an identical file appears in more than one split")
    if kept["label"].isna().any():
        stop(f"classes not in config: {sorted(set(kept.loc[kept['label'].isna(), 'genetic']))}")
    pool = kept["split"].isin(["train", "val"])
    if (kept.loc[pool, "fold"] < 0).any() or (kept.loc[~pool, "fold"] >= 0).any():
        stop("fold column is inconsistent with the split")

    log("\nExclusions by class and reason:")
    reasons = m["exclude_reason"].replace("", "(kept)")
    log(pd.crosstab(m["genetic"], reasons, margins=True).to_string())

    order = ["train", "val", "test"]
    log("\nImages per class and split:")
    log(pd.crosstab(kept["genetic"], kept["split"], margins=True)[order + ["All"]].to_string())

    sections = kept.groupby(["genetic", "split"])["group"].nunique().unstack()[order]
    sections.loc["All"] = sections.sum()
    sections["All"] = sections.sum(axis=1)
    log("\nSections (groups) per class and split:")
    log(sections.to_string())

    frac = kept.groupby("split")["group"].nunique()[order] / kept["group"].nunique()
    log("\nShare of sections per split:", {k: round(v, 3) for k, v in frac.items()})
    missing = [(c, s) for c in cfg["classes"] for s in order if sections.loc[c, s] == 0]
    if missing:
        stop(f"some class has no sections in a split: {missing}")

    log("\nSections per CV fold (train+val only):")
    log(kept[pool].groupby("fold")["group"].nunique().to_string())


def main():
    cfg = load_config()
    meta_path = Path("notes/metadata.csv")
    if not meta_path.exists():
        stop(f"{meta_path} not found: run scripts/02_inspect.py first")
    m = pd.read_csv(meta_path)
    needed = {"relpath", "sha256", "section_id", "genetic", "ok", "width", "height", "modality"}
    if needed - set(m.columns):
        stop(f"metadata.csv is missing columns {sorted(needed - set(m.columns))}: rerun 01 and 02")

    apply_exclusions(m, cfg)
    build_groups(m)
    m["excluded"] = m["exclude_reason"] != ""
    make_split(m, cfg)
    check_and_report(m, cfg)

    cols = REQUIRED_COLS + [c for c in OPTIONAL_COLS if c in m.columns]
    OUT_PATH.parent.mkdir(exist_ok=True)
    m[cols].to_csv(OUT_PATH, index=False)
    log(f"\nWrote {OUT_PATH}: {len(m)} rows, {int((~m['excluded']).sum())} kept, columns {cols}")
    LOG_PATH.parent.mkdir(exist_ok=True)
    LOG_PATH.write_text("\n".join(_lines), encoding="utf-8")


if __name__ == "__main__":
    main()