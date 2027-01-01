"""Calibrate pixel size from the burned-in scale bars -> notes/scale.csv.

Usage (from the repo root):
    python scripts/09_scale_bars.py          # measure bars; use labels from notes/scale_bars.csv
    python scripts/09_scale_bars.py --ocr    # also read missing labels with EasyOCR

Steps: (1) measure every image's bar length in pixels; (2) get each section's label value
(all images of a section share one field of view, so one label per section), from
notes/scale_bars.csv (columns section_id,bar_um) or by OCR; (3) um_per_px = bar_um / bar_px.
Writes notes/scale.csv, updates notes/scale_bars.csv, and saves figures/scale_bar_check.png.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from rockclass.data.scale_bar import PLAUSIBLE_UM, label_region, measure_bar_px, read_bar_label
from rockclass.utils import load_config

LABELS = Path("notes/scale_bars.csv")
OUT = Path("notes/scale.csv")


def camera(df):
    return df["width"].astype(int).astype(str) + "x" + df["height"].astype(int).astype(str)


def measure_all(kept, raw):
    rows = []
    for r in tqdm(kept.itertuples(), total=len(kept), desc="measuring bars"):
        with Image.open(raw / r.relpath) as im:
            px, pos = measure_bar_px(im)
        rows.append({"relpath": r.relpath, "bar_px": px,
                     "bar_x": pos[0] if pos else None, "bar_y": pos[1] if pos else None})
    return kept.merge(pd.DataFrame(rows), on="relpath")


def section_labels(m, raw, use_ocr, redo_ocr):
    """One label value per section: manual entries are kept; missing ones are read by OCR."""
    if LABELS.exists():
        labels = pd.read_csv(LABELS)
    else:
        labels = pd.DataFrame(columns=["section_id", "bar_um", "source"])
    if "source" not in labels:
        labels["source"] = "manual"
    if redo_ocr:
        labels = labels[labels["source"] != "ocr"]
    labels["bar_um"] = pd.to_numeric(labels["bar_um"], errors="coerce")
    labels = labels.dropna(subset=["bar_um"])
    missing = sorted(set(m["section_id"]) - set(labels["section_id"]))
    if missing and use_ocr:
        import easyocr                                   # only needed for --ocr
        import torch
        reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
        first = (m.dropna(subset=["bar_px"]).sort_values("image_idx")
                 .drop_duplicates("section_id").set_index("section_id"))
        new = []
        for sec in tqdm(missing, desc="OCR labels"):
            if sec not in first.index:
                continue
            r = first.loc[sec]
            with Image.open(raw / r["relpath"]) as im:
                val = read_bar_label(im, reader, int(r["bar_x"]), int(r["bar_y"]), int(r["bar_px"]))
            new.append({"section_id": sec, "bar_um": val, "source": "ocr"})
        got = [n for n in new if n["bar_um"] is not None]
        labels = pd.concat([labels, pd.DataFrame(got)], ignore_index=True)
        labels.to_csv(LABELS, index=False)
        print(f"OCR read {len(got)}/{len(new)} labels; saved to {LABELS}. "
              "Check figures/scale_label_check_*.png before trusting them.")
    return labels


def label_figure(m, raw, labels, per_page=60):
    """Label crops with the value OCR read, 60 per page, for visual verification of every value."""
    ocr = labels[labels["source"] == "ocr"]          # index = row number in the CSV (0-based)
    if ocr.empty:
        return
    first = (m.dropna(subset=["bar_px"]).sort_values("image_idx")
             .drop_duplicates("section_id").set_index("section_id"))
    cols = 6
    for page, start in enumerate(range(0, len(ocr), per_page), start=1):
        chunk = ocr.iloc[start:start + per_page]
        rows = int(np.ceil(len(chunk) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 1.2 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, r in zip(axes.flat, chunk.itertuples()):
            f = first.loc[r.section_id]
            with Image.open(raw / f["relpath"]) as im:
                reg = label_region(im, int(f["bar_x"]), int(f["bar_y"]), int(f["bar_px"]))
            if reg is not None:
                ax.imshow(reg, cmap="gray")
            ax.set_title(f"#{r.Index}  read: {r.bar_um:g}", fontsize=8)
        fig.tight_layout()
        fig.savefig(f"figures/scale_label_check_{page}.png", dpi=110)
        plt.close(fig)
    print(f"wrote {page} label-check page(s): figures/scale_label_check_*.png "
          f"(#N = 0-based row N of {LABELS})")


def check_figure(m, raw, n=16, seed=0):
    sample = m.dropna(subset=["bar_px"]).sample(min(n, len(m)), random_state=seed)
    fig, axes = plt.subplots(4, 4, figsize=(14, 8))
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, sample.itertuples()):
        with Image.open(raw / r.relpath) as im:
            w, h = im.size
            ax.imshow(im.convert("RGB").crop((int(w * 0.7), int(h * 0.8), w, h)))
        x, y = r.bar_x - int(w * 0.7), r.bar_y - int(h * 0.8)
        ax.plot([x, x + r.bar_px], [y, y], color="cyan", lw=1)
        ax.set_title(f"{r.bar_px:.0f}px, label {r.bar_um}", fontsize=8)
    fig.suptitle("Detected bar (cyan line) should cover the red bar exactly")
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/scale_bar_check.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", action="store_true", help="read missing section labels with EasyOCR")
    ap.add_argument("--redo-ocr", action="store_true", help="discard earlier OCR values and read again")
    args = ap.parse_args()
    cfg = load_config()
    raw = Path(cfg["raw_dir"])
    split = pd.read_csv("splits/split_v1.csv")
    kept = split[~split["excluded"]].copy()

    m = measure_all(kept, raw)
    no_bar = m["bar_px"].isna()
    print(f"\nBar found in {int((~no_bar).sum())}/{len(m)} images")
    if no_bar.any():
        print("  no bar found, e.g.:", m.loc[no_bar, "relpath"].head(5).tolist())

    spread = m.groupby("section_id")["bar_px"].agg(lambda s: s.max() - s.min())
    bad = spread[spread > 3]
    print(f"Sections whose images disagree on bar length by >3 px: {len(bad)}",
          bad.head(5).to_dict() if len(bad) else "")

    labels = section_labels(m, raw, args.ocr, args.redo_ocr)
    m = m.merge(labels[["section_id", "bar_um"]], on="section_id", how="left")
    implausible = m["bar_um"].notna() & ~m["bar_um"].isin(PLAUSIBLE_UM)
    if implausible.any():
        print("Implausible label values:", sorted(m.loc[implausible, "bar_um"].unique()))
    no_label = sorted(m.loc[m["bar_um"].isna(), "section_id"].unique())
    print(f"Sections without a label value: {len(no_label)}", no_label[:5])

    # One field of view per section: use the section's median bar length (robust to +-1 px JPEG noise)
    m["bar_px_section"] = m.groupby("section_id")["bar_px"].transform("median")
    # Sections whose bar cannot be detected (e.g. no white box) can get a hand-measured length in
    # an optional bar_px column of notes/scale_bars.csv; it is used only where nothing was measured.
    if "bar_px" in labels:
        manual = labels.dropna(subset=["bar_px"]).set_index("section_id")["bar_px"]
        fill = m["bar_px_section"].isna()
        m.loc[fill, "bar_px_section"] = m.loc[fill, "section_id"].map(manual)
        print(f"Hand-measured bar lengths used for {m.loc[fill & m['bar_px_section'].notna(), 'section_id'].nunique()} section(s)")
    m["um_per_px"] = m["bar_um"] / m["bar_px_section"]
    m["camera"] = camera(m)
    Path("figures").mkdir(exist_ok=True)
    check_figure(m, raw)
    label_figure(m, raw, labels)
    print("\nwrote figures/scale_bar_check.png")

    have = m.dropna(subset=["um_per_px"])
    if len(have):
        print("\nDistinct um-per-pixel values per camera (sections). A microscope has only a few objectives,")
        print("so each camera should show a few clusters; isolated values usually mean a misread label:")
        sec_vals = have.drop_duplicates("section_id").assign(um=lambda d: d["um_per_px"].round(3))
        print(sec_vals.groupby(["camera", "um", "bar_um"]).size().rename("sections").to_string())
        sec = have.drop_duplicates("section_id")
        print("\nSections per class and label value (magnification confound check):")
        print(pd.crosstab(sec["genetic"], sec["bar_um"]).to_string())

    m[["relpath", "section_id", "camera", "bar_px", "bar_px_section", "bar_um", "um_per_px"]].to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")
    # Images without their own bar are fine when their section has one (shared field of view);
    # only images left without a um-per-pixel value block 10_preprocess.py.
    lacking = m["um_per_px"].isna()
    if lacking.any():
        print("Sections without um_per_px:", sorted(m.loc[lacking, "section_id"].unique()))
        sys.exit("Some images lack a bar length or label: fix these before 10_preprocess.py.")


if __name__ == "__main__":
    main()
