from pathlib import Path

import pandas as pd
from tqdm import tqdm

from rockclass.data.image_checks import color_stats, inspect
from rockclass.utils import load_config


def main():
    cfg = load_config()
    RAW = Path(cfg["raw_dir"])
    man = pd.read_csv("notes/manifest.csv")
    rows = []
    for rel in tqdm(man["relpath"]):
        rec = {"relpath": rel, **inspect(RAW / rel)}
        if rec["ok"]:
            rec.update(color_stats(RAW / rel))
        rows.append(rec)
    meta = man.merge(pd.DataFrame(rows), on="relpath")
    print("failed to open:", (~meta["ok"]).sum())
    meta.to_csv("notes/metadata.csv", index=False)


if __name__ == "__main__":
    main()