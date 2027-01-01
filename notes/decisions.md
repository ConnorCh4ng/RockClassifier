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

## Target pixel size for resampling: 1.77 µm/px (2027-01-01)

`scripts/10_preprocess.py` resamples every kept image so that one pixel covers the same
distance. The target was chosen from its candidate table with this rule: at least 95 % of
images must still fit a 384-px patch, and among those, upsample as few images as possible
(upsampling adds blur, not detail). 0.893 and 1.770 qualify; 1.770 upsamples fewer images
(65 % vs 86 %). 3.571 and 3.597 fail the rule (only 90.8 % fit 384 px).

As a check, 3.597 was also run into a separate folder (`data/processed_3.597/`, tables in
`notes/processed_3.597.csv` and `notes/patch_stats_3.597.csv`):

| | 1.77 (chosen) | 3.597 |
|---|---:|---:|
| resize factor min / median / max | 0.16 / 2.02 / 2.24 | 0.08 / 0.99 / 1.10 |
| images upsampled | 65 % | ~0 % |
| kept images too small for 224 / 384 px | 24 (all sedimentary) | 239 (183 sedimentary, 56 metamorphic) |
| whole train sections lost at 224 px (XPL) | 2 (sedimentary) | 18 (16 sedimentary, 2 metamorphic) |
| whole val sections lost at 224 px (XPL) | 0 of 47 | 6 of 47 (4 sedimentary, 2 metamorphic) |
| 128-px grid patches per image (ign / met / sed) | 220 / 213 / 129 | 48 / 48 / 29 |

Decision: **1.77 µm/px.** 3.597 removes the upsampling, but the images it makes too small are
mostly sedimentary (high-magnification photos shrink a lot), so it would drop 6 of the 47
validation sections and bias both training and section-level balanced accuracy. The cost of
1.77 is that the 500 µm-label images (about 3.57 µm/px) are enlarged about 2x and look blurrier.

Known side effect either way: sedimentary sections were photographed at higher magnification
more often (50/100 µm labels: 23 sedimentary sections, 7 metamorphic, 0 igneous), so after
resampling they are smaller images with fewer patches. Image size, field of view or blur may
carry class information, and should be checked when reading the CNN results.
