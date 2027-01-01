# Decisions

## 2026-12-31: Switch from the Kaggle dataset to Nanjing thin sections

We are replacing the Kaggle `salmaneunus/rock-classification` dataset (2,083 web
photos, 7 rock types) with the Nanjing University thin-section photomicrograph
dataset (PPL/XPL micrographs, 3 genetic classes: igneous, sedimentary, metamorphic).

Problems with the Kaggle dataset:

- **License:** none stated.
- **Content:** images are scraped from the web, and many are not single specimens.
  In a hand-labelled random sample of 116, only 36 were specimens; the rest were
  outcrops (29), piles (26), processed stone (17) or not rock (8).
- **Duplicates:** 35 sets of byte-identical images (38 extra copies), 9 of them
  spanning more than one rock type. Among the remaining files, 55 more sets share
  a perceptual hash, 1 of them across rock types.
- **No specimen IDs:** photos of the same rock cannot be kept on one side of a split.

Why the Nanjing dataset:

- **License:** Creative Commons. TODO: record the exact variant and source link.
- **Content:** lab-acquired micrographs only.
- **Groups:** thin-section IDs can be used to keep each section within one split.

The Kaggle work is preserved at the git tag `kaggle-attempt`.

## Near-duplicate review (NJU)

`scripts/03_dedup.py` with pHash/dHash cut-offs of 10 flagged 13 image pairs from
different sections. Images from the same section are usually 18-36 apart, and no
cross-section pair was close on both hashes. All 13 were checked by eye (notebook
Pair viewer, with full-resolution crops for the two same-rock pairs 变8云英岩 2/3 and
沉28沉积石英岩 2/3). None shows the same field of view, so none is a duplicate.
`notes/confirmed_dup_pairs.csv` is left empty, and each thin section is its own split group.
