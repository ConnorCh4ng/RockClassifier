from pathlib import Path

import pandas as pd

from rockclass.data.dedup import UnionFind
from rockclass.data.splits import assign_folds, group_split, mark
from rockclass.utils import load_config


def main():
    cfg = load_config()
    seed = cfg["seed"]
    m = pd.read_csv("notes/metadata.csv")
    m["exclude_reason"] = ""
    mark(m, ~m["ok"], "corrupt")
    mark(m, m[["width", "height"]].min(axis=1) < cfg["image"]["min_short_side"], "too_small")

    uf = UnionFind(m["section_id"].unique())
    conf = Path("notes/confirmed_dup_pairs.csv")
    if conf.exists():
        by_path = m.set_index("relpath")
        for a, b in pd.read_csv(conf)[["relpath_a", "relpath_b"]].itertuples(index=False):
            if by_path.loc[a, "genetic"] != by_path.loc[b, "genetic"]:
                mark(m, m["relpath"].isin([a, b]), "label_conflict")
            else:
                uf.union(by_path.loc[a, "section_id"], by_path.loc[b, "section_id"])
    m["group"] = ["g%04d" % k for k in pd.factorize(m["section_id"].map(uf.find))[0]]
    m["excluded"] = m["exclude_reason"] != ""

    inc = m[~m["excluded"]]
    rest, test = group_split(inc, cfg["split"]["test_folds"], seed)
    train, val = group_split(rest, cfg["split"]["val_folds"], seed)
    m["split"] = "excluded"
    for name, part in (("train", train), ("val", val), ("test", test)):
        m.loc[part.index, "split"] = name
    m["label"] = m["genetic"].map({c: i for i, c in enumerate(sorted(cfg["classes"]))})
    m["fold"] = assign_folds(m, m["split"].isin(["train", "val"]), cfg["split"]["cv_folds"], seed)

    kept = m[~m["excluded"]]
    assert (kept.groupby("group")["split"].nunique() == 1).all()
    assert kept.groupby("sha256")["split"].nunique().max() == 1
    print(pd.crosstab(kept["genetic"], kept["split"], margins=True).to_markdown())
    print(kept.groupby("split")["group"].nunique())
    print(m.groupby(["genetic", "exclude_reason"]).size())

    cols = ["relpath", "sha256", "section_id", "group", "rock_name", "genetic", "label",
            "modality", "width", "height", "excluded", "exclude_reason", "split", "fold"]
    Path("splits").mkdir(exist_ok=True)
    m[cols].to_csv("splits/split_v1.csv", index=False)


if __name__ == "__main__":
    main()