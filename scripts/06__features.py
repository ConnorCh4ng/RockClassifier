from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from rockclass.features.power_spectrum import pk_features
from rockclass.utils import load_config


def main():
    cfg = load_config()
    RAW = Path(cfg["raw_dir"])
    S, nb = cfg["image"]["fit_size"], cfg["pk"]["n_bins"]
    split = pd.read_csv("splits/split_v1.csv")
    kept = split[~split["excluded"]]
    feats = np.stack([pk_features(RAW / r, S, nb) for r in tqdm(kept["relpath"])])
    F = pd.DataFrame(feats, columns=[f"pk_{i:02d}" for i in range(nb)])
    F.insert(0, "relpath", kept["relpath"].to_numpy())
    Path("features").mkdir(exist_ok=True)
    F.to_csv("features/pk.csv", index=False)


if __name__ == "__main__":
    main()