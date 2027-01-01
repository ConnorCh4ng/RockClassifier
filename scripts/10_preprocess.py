"""Resample every kept image to one physical pixel size -> data/processed/, plus patch statistics.

Usage (from the repo root):
    python scripts/10_preprocess.py            # needs scale.target_um_per_px in configs/data.yaml
    python scripts/10_preprocess.py --force    # redo images that already exist

If scale.target_um_per_px is null, the script prints a table of candidate targets (how many
images would still be large enough for each patch size) and stops, so you can choose one.
Each image: remove the scale bar (CropBottom), then resize by um_per_px / target, so that one
pixel covers the same distance in every image. Saved as JPEG quality 95 under the same relpath.
Writes notes/processed.csv and notes/patch_stats.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from rockclass.data.patches import grid_positions, patch_std
from rockclass.data.transforms import CropBottom
from rockclass.utils import load_config


def candidate_table(m, frac, sizes):
    """For several targets: share of images whose short side after resampling >= each patch size."""
    short = np.minimum(m["width"], m["height"] * (1 - frac))
    q = m["um_per_px"].quantile([0.05, 0.5, 0.95]).round(3).to_dict()
    print("um per pixel in the data, 5% / 50% / 95%:", q)
    rows = []
    for t in np.round(np.quantile(m["um_per_px"], [0.1, 0.25, 0.5, 0.75, 0.9]), 3):
        new_short = short * m["um_per_px"] / t
        row = {"target_um_per_px": t, "upsampled_share": round(float((m["um_per_px"] > t).mean()), 2)}
        for s in sizes:
            row[f">= {s}px"] = round(float((new_short >= s).mean()), 3)
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nPick a target where nearly all images still fit your largest patch size, and where few "
          "images are upsampled a lot (upsampling adds no detail). Set scale.target_um_per_px.")


def patch_stats(m, out_dir, sizes, thresh):
    rows = []
    for r in tqdm(m.itertuples(), total=len(m), desc="patch statistics"):
        with Image.open(out_dir / r.relpath) as im:
            img = im.convert("RGB")
        for s in sizes:
            pos = grid_positions(*img.size, s, s)
            empty = sum(patch_std(img.crop((x, y, x + s, y + s))) < thresh for x, y in pos)
            rows.append({"relpath": r.relpath, "genetic": r.genetic, "modality": r.modality,
                         "patch_size": s, "n_patches": len(pos), "n_empty": empty})
    st = pd.DataFrame(rows)
    st.to_csv("notes/patch_stats.csv", index=False)
    summary = st.groupby(["patch_size", "genetic"]).agg(
        images=("relpath", "size"), too_small=("n_patches", lambda x: int((x == 0).sum())),
        patches=("n_patches", "sum"), empty=("n_empty", "sum"))
    summary["empty_share"] = (summary["empty"] / summary["patches"]).round(3)
    summary["all_empty_images"] = st.assign(all_empty=(st.n_patches > 0) & (st.n_empty == st.n_patches)) \
        .groupby(["patch_size", "genetic"])["all_empty"].sum()
    print("\nGrid patches per patch size and class (stride = patch size):")
    print(summary.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    raw, scale = Path(cfg["raw_dir"]), cfg["scale"]
    out_dir = Path(scale["processed_dir"])
    frac = cfg["image"]["crop_bottom_frac"]
    sizes, thresh = cfg["patches"]["sizes"], cfg["patches"]["empty_std_thresh"]

    split = pd.read_csv("splits/split_v1.csv")
    sc = pd.read_csv("notes/scale.csv")[["relpath", "um_per_px"]]
    m = split[~split["excluded"]].merge(sc, on="relpath", how="left")
    if m["um_per_px"].isna().any():
        sys.exit(f"{int(m['um_per_px'].isna().sum())} images have no um_per_px: run 09_scale_bars.py")

    target = scale.get("target_um_per_px")
    if target is None:
        candidate_table(m, frac, sizes)
        sys.exit("\nscale.target_um_per_px is not set in configs/data.yaml.")

    crop = CropBottom(frac)
    rows = []
    for r in tqdm(m.itertuples(), total=len(m), desc=f"resampling to {target} um/px"):
        dst = out_dir / r.relpath
        factor = r.um_per_px / target
        if not dst.exists() or args.force:
            with Image.open(raw / r.relpath) as im:
                img = crop(im.convert("RGB"))
            new = (max(1, round(img.width * factor)), max(1, round(img.height * factor)))
            img = img.resize(new, Image.LANCZOS)
            dst.parent.mkdir(parents=True, exist_ok=True)
            img.save(dst, quality=95)
        with Image.open(dst) as im:
            rows.append({"relpath": r.relpath, "factor": round(factor, 4),
                         "proc_width": im.width, "proc_height": im.height})
    proc = pd.DataFrame(rows)
    proc.to_csv("notes/processed.csv", index=False)
    print(f"\nwrote {len(proc)} images to {out_dir} and notes/processed.csv")
    print(f"resize factor: min {proc.factor.min():.2f}, median {proc.factor.median():.2f}, "
          f"max {proc.factor.max():.2f}; upsampled (factor > 1): {(proc.factor > 1).mean():.0%}")

    patch_stats(m, out_dir, sizes, thresh)


if __name__ == "__main__":
    main()
