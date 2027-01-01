from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rockclass.data.dedup import hamming_matrix, near_pairs
from rockclass.utils import load_config


def main():
    cfg = load_config()
    meta = pd.read_csv("notes/metadata.csv")
    ok = meta[meta["ok"]].reset_index(drop=True)
    Dp, Dd = hamming_matrix(ok["phash"]), hamming_matrix(ok["dhash"])

    nn = Dp.copy()
    np.fill_diagonal(nn, 99)
    Path("figures").mkdir(exist_ok=True)
    plt.hist(nn.min(axis=1), bins=range(0, 40))
    plt.xlabel("nearest-neighbour pHash distance")
    plt.savefig("figures/dedup_nn_hist.png", dpi=150)

    pairs = near_pairs(Dp, Dd, cfg["dedup"]["t_phash"], cfg["dedup"]["t_dhash"])
    rows = [{"relpath_a": ok.relpath[i], "relpath_b": ok.relpath[j],
             "section_a": ok.section_id[i], "section_b": ok.section_id[j],
             "genetic_a": ok.genetic[i], "genetic_b": ok.genetic[j],
             "d_phash": int(Dp[i, j]), "d_dhash": int(Dd[i, j])}
            for i, j in pairs if ok.section_id[i] != ok.section_id[j]]
    pd.DataFrame(rows).to_csv("notes/cross_section_pairs.csv", index=False)
    print(f"{len(pairs)} near pairs, {len(rows)} across different sections")


if __name__ == "__main__":
    main()