from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from rockclass.features.power_spectrum import k_centers
from rockclass.utils import load_config
from rockclass.viz.eda import plot_pk_by_class


def main():
    cfg = load_config()
    Path("figures").mkdir(exist_ok=True)
    split = pd.read_csv("splits/split_v1.csv")
    kept = split[~split["excluded"]]

    summary = kept.groupby("genetic").agg(images=("relpath", "size"),
                                          sections=("section_id", "nunique"))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    summary["images"].plot.bar(ax=ax[0], title="Images per class")
    summary["sections"].plot.bar(ax=ax[1], title="Thin sections per class")
    fig.tight_layout()
    fig.savefig("figures/class_balance.png", dpi=200)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    kept.groupby("section_id").size().plot.hist(ax=ax, bins=20, title="Images per thin section")
    fig.savefig("figures/images_per_section.png", dpi=200)

    F = pd.read_csv("features/pk.csv")
    pk_cols = [c for c in F.columns if c.startswith("pk_")]
    kc = k_centers(cfg["image"]["fit_size"], cfg["pk"]["n_bins"])
    d = kept[kept["split"] == "train"].merge(F, on="relpath")
    mods = list(d["modality"].dropna().unique()) or [None]
    fig, axes = plt.subplots(1, len(mods), figsize=(6 * len(mods), 4), squeeze=False)
    for ax, mod in zip(axes[0], mods):
        sub = d if mod is None else d[d["modality"] == mod]
        plot_pk_by_class(sub, kc, pk_cols, ax=ax)
        ax.set_title(mod or "all images")
    fig.tight_layout()
    fig.savefig("figures/pk_by_class.png", dpi=200)


if __name__ == "__main__":
    main()