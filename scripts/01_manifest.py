"""Build notes/manifest.csv: one row per image, with thin-section ID, class and rock name.

Usage (from the repo root):
    python scripts/01_manifest.py            # build the manifest
    python scripts/01_manifest.py --inspect  # also print every table sheet

Everything printed is also saved to notes/manifest_log.txt (UTF-8, so Chinese text survives).
"""
import argparse
import difflib
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from rockclass.data.hashing import sha256
from rockclass.data.nju import load_info, parse
from rockclass.utils import load_config

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
TABLE_EXTS = {".xlsx", ".xls", ".csv"}
LOG_PATH = Path("notes/manifest_log.txt")
OUT_PATH = Path("notes/manifest.csv")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 60)

_lines = []


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    _lines.append(text)


def save_log():
    LOG_PATH.parent.mkdir(exist_ok=True)
    LOG_PATH.write_text("\n".join(_lines), encoding="utf-8")


def stop(message):
    """Save the log and exit with a readable message instead of a traceback."""
    log("\nSTOPPED: " + message)
    save_log()
    sys.exit(1)


def describe_files(files, raw):
    log("File types:", dict(Counter(p.suffix.lower() for p in files)))
    rels = [p.relative_to(raw) for p in files if p.suffix.lower() in IMG_EXTS]
    log("Path depths (number of path parts):", dict(Counter(len(r.parts) for r in rels)))
    for top, n in sorted(Counter(r.parts[0] for r in rels).items()):
        log(f"  {top}: {n} images, e.g. {next(r.name for r in rels if r.parts[0] == top)}")


def describe_tables(files):
    for t in [p for p in files if p.suffix.lower() in TABLE_EXTS]:
        sheets = ({"csv": pd.read_csv(t)} if t.suffix.lower() == ".csv"
                  else pd.read_excel(t, sheet_name=None))
        for name, df in sheets.items():
            log(f"\n=== {t.name} | sheet '{name}' | shape {df.shape}")
            log("columns:", df.columns.tolist())
            log(df.head(8).to_string())


def build_image_table(files, raw, class_folders):
    imgs = [p for p in files if p.suffix.lower() in IMG_EXTS]
    man = pd.DataFrame({"relpath": [p.relative_to(raw).as_posix() for p in imgs]})
    man["folder_class"] = [class_folders.get(Path(r).parts[0]) for r in man["relpath"]]
    man = man.join(man["relpath"].apply(parse).apply(pd.Series))

    unknown = man["folder_class"].isna()
    if unknown.any():
        tops = sorted({Path(r).parts[0] for r in man.loc[unknown, "relpath"]})
        stop(f"top-level folders not in class_folders (configs/data.yaml): {tops}. "
             "Check raw_dir points at the folder that contains the three class folders.")
    bad = man["section_id"].isna()
    if bad.any():
        stop(f"parse() could not read {bad.sum()} file names, e.g. "
             f"{man.loc[bad, 'relpath'].head(5).tolist()}")
    man["section_id"] = man["section_id"].astype(str).str.strip()
    return man


def report_unmatched(m, info):
    """Explain images whose section ID has no table row, with the closest table IDs."""
    unmatched = m["_merge"] != "both"
    if not unmatched.any():
        return
    bad = m.loc[unmatched, ["folder_class", "section_id"]].drop_duplicates()
    log(f"\n{unmatched.sum()} images from {len(bad)} sections have no table row:")
    for cls, sid in bad.itertuples(index=False):
        same_class = info.loc[info["genetic"] == cls, "section_id"].tolist()
        near = difflib.get_close_matches(sid, same_class, n=3, cutoff=0.6)
        other = info.loc[(info["section_id"] == sid) & (info["genetic"] != cls), "genetic"].tolist()
        hint = f"  <- listed under {other} instead" if other else ""
        log(f"  [{cls}] {sid!r}  closest in its table: {near}{hint}")
    stop("fix the ID mismatches listed above, then rerun.")


def cross_check_photos(m, info):
    """Compare file names on disk with the photo lists in the tables."""
    stems = m["relpath"].map(lambda r: Path(r).stem.strip())
    not_listed = [r for r, s, p in zip(m["relpath"], stems, m["photos"]) if s not in p]
    log(f"\nImages not listed in their section's photo column: {len(not_listed)}",
        not_listed[:5] if not_listed else "")
    no_file = sorted({x for p in info["photos"] for x in p} - set(stems))
    log(f"Photo names in the tables with no image file: {len(no_file)}",
        no_file[:5] if no_file else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true", help="print every table sheet")
    args = ap.parse_args()

    cfg = load_config()
    raw = Path(cfg["raw_dir"])
    if not raw.is_dir():
        stop(f"raw_dir {raw} does not exist (run from the repo root?)")
    files = sorted(p for p in raw.rglob("*") if p.is_file())
    describe_files(files, raw)
    if args.inspect:
        describe_tables(files)

    man = build_image_table(files, raw, cfg["class_folders"])
    info = load_info(raw)
    info["section_id"] = info["section_id"].astype(str).str.strip()

    m = man.merge(info, left_on=["folder_class", "section_id"], right_on=["genetic", "section_id"],
                  how="left", validate="many_to_one", indicator=True)
    report_unmatched(m, info)
    if set(m["genetic"]) != set(cfg["classes"]):
        stop(f"classes found {sorted(set(m['genetic']))} differ from config {cfg['classes']}")

    used = set(zip(m["genetic"], m["section_id"]))
    unused = [k for k in zip(info["genetic"], info["section_id"]) if k not in used]
    if unused:
        log(f"\nNote: {len(unused)} table rows have no images, e.g. {unused[:5]}")
    cross_check_photos(m, info)

    m = m.drop(columns=["_merge", "folder_class", "photos"])
    m["section_id_raw"] = m["section_id"]
    m["section_id"] = m["genetic"].str[:3] + "_" + m["section_id_raw"]
    m["sha256"] = [sha256(raw / r) for r in tqdm(m["relpath"], desc="hashing")]

    summary = m.groupby("genetic").agg(images=("relpath", "size"),
                                       sections=("section_id", "nunique"),
                                       rock_types=("rock_name", "nunique"))
    log("\n" + summary.to_string())
    log(f"Total: {len(m)} images, {m['section_id'].nunique()} sections")
    per_section = m.groupby("section_id").size()
    log("Images per section:", dict(sorted(Counter(per_section).items())))

    OUT_PATH.parent.mkdir(exist_ok=True)
    m.to_csv(OUT_PATH, index=False)
    log(f"\nWrote {OUT_PATH} with {len(m)} rows.")
    save_log()


if __name__ == "__main__":
    main()