# Milestone 2 overnight report (not final: for review)

## Update: second attempt (permissions widened: read data/, add to data/, edit configs and code)

### 09 scale-bar OCR: fixed (code change, uncommitted)

First `09_scale_bars.py --ocr` run: bars found in 2571/2589 images, but **OCR read 0/261 labels**.
Two bugs in `src/rockclass/data/scale_bar.py`, found by saving the crops the OCR was given:

1. `label_region()` cropped only the bar's width and stopped climbing at the first mostly
   non-white row. On short bars ("100 µm" on a 112-px bar) the text is wider than the bar and its
   bottom row is mostly red, so the crop held only the bar's end ticks. Now it finds the white
   box's own edges (from the margin below the bar, counting the red ticks as inside the box),
   climbs while the box's margin columns stay white, and skips the tick-only rows.
2. `read_bar_label()` used a digits-only allowlist, which made EasyOCR read "µm" as digits
   ("500 µm" came back as "5004" or "50040"). It now reads free text and parses it with a new
   `parse_label_um()`: it takes the number in front of the unit, or else the longest plausible
   leading part of a run of digits.

No function signatures changed. New tests are in `tests/test_scale_bar.py` (parser cases, and a label
wider than its bar). `pytest`: 31 passed. Spot check before the full rerun: 8/8 sections with
existing labels gave the same value, and 5/5 previously failing sections read values that match
their crops (100, 500, 500, 500, 200).

Full rerun: **OCR read 257/261** missing labels, so 319 sections are labelled by OCR. The µm/px clusters per camera:

| camera | µm/px | label | sections |
|---|---:|---:|---:|
| 1280x1024 | 0.442 | 50 | 3 |
| 1280x1024 | 0.893 | 100 | 24 |
| 1280x1024 | 1.770 / 1.786 | 200 | 44 + 17 |
| 1280x1024 | 3.571 / 3.597 | 500 | 81 + 108 |
| 1280x1024 | 3.968 | 500 | 1 (see below) |
| 4908x3264 | 0.282 | 100 | 1 (see below) |
| 4908x3264 | 0.562 / 0.563 | 200 | 8 + 8 |
| 4908x3264 | 1.134 | 500 | 24 |

### Sections fixed by hand (`source=manual_visual` in notes/scale_bars.csv: please check)

I read these from corner crops, where the label is clearly legible:

| section | label | why not OCR |
|---|---:|---|
| ign_火27伟晶岩2 | 500 µm | OCR returned nothing |
| met_变17斜长角闪岩3 | 500 µm | OCR returned nothing |
| met_变69角闪石片岩2 | 200 µm | OCR returned nothing |
| sed_沉24砂屑磷块岩1 | 100 µm | OCR returned nothing |
| met_变9电气石千枚岩1 | 100 µm, **bar_px 112 measured by hand** | no white box: red label and bar drawn directly on the rock, so the detector finds no bar |

For 变9, the longest red run in the corner is exactly 112 px in all 8 images, matching the other
100 µm bars on this camera. To allow this, `09_scale_bars.py` now accepts an optional `bar_px`
column in `notes/scale_bars.csv`, used only for sections with no measured bar.

`09_scale_bars.py` also used to stop if *any* image lacked its own bar. It uses each section's
median bar anyway (one field of view per section), so it now stops only if an image ends up
without µm/px. The 18 images without a detected bar belong to sections that have one, apart from 变9.

### Flagged but left as they are

- **met_变13十字石片岩2 (3.968 µm/px):** the "500 µm" box runs off the right edge of the image, so the
  bar is cut off: 126 px measured, against 139-140 for other 500 µm bars. The true value is probably
  ~3.57 (about 11 % smaller). I left it as measured because the true length is inferred, not measured.
- **met_变62板岩2 (0.282 µm/px):** the label really reads "100 µm", but the bar is 355 px, the same as the
  200 µm bars on that camera. Either the printed label is wrong or another objective was used.
- **ign_火20珍珠岩1:** its images disagree on bar length by 76 px. The median is used.

### Target pixel size: 1.77 µm/px (set in configs/data.yaml, uncommitted)

The final `09_scale_bars.py` run finished with every kept image having a µm/px value.
`10_preprocess.py` with a null target printed:

| target_um_per_px | upsampled_share | >= 128px | >= 224px | >= 384px |
|---:|---:|---:|---:|---:|
| 0.893 | 0.86 | 1.000 | 1.000 | 1.000 |
| **1.770** | **0.65** | 1.000 | 0.991 | **0.991** |
| 3.571 | 0.59 | 0.991 | 0.908 | 0.908 |
| 3.597 | 0.34 | 0.991 | 0.908 | 0.908 |

Rule used: `>= 384px` at least 0.95, then the lowest `upsampled_share`. 0.893 and 1.770 qualify, and
1.770 upsamples fewer images (0.65 vs 0.86), so **target = 1.77**. Caveat: 65 % of images are still
upsampled, mostly the 500 µm-label images at ~3.57 µm/px, which are enlarged about 2x. That adds
blur, not detail. (The candidate table uses all kept images' µm/px, including test sections; it is
pixel-size metadata only, with no labels or predictions.)

`data/processed/` did not exist before the run, so every resampled image was made fresh at 1.77.

### Comparison run: target 3.597 (kept in data/processed_3.597, not used)

Run into a separate folder, so the 1.77 images were untouched. Afterwards `configs/data.yaml`,
`notes/processed.csv` and `notes/patch_stats.csv` were restored to the 1.77 versions.

| | 1.77 (chosen) | 3.597 |
|---|---:|---:|
| resize factor min / median / max | 0.16 / 2.02 / 2.24 | 0.08 / 0.99 / 1.10 |
| images upsampled | 65 % | ~0 % (only the cut-off 变13 section, factor 1.10) |
| kept images too small for 224 / 384 px | 24 (all sedimentary) | 239 (183 sedimentary, 56 metamorphic) |
| XPL train/val images too small for 224 px | 14 / 1944 | 167 / 1944 |
| whole train sections lost at 224 px | 2 (sedimentary) | 18 (16 sedimentary, 2 metamorphic) |
| whole **val** sections lost at 224 px | 0 | **6 of 47** (4 sedimentary, 2 metamorphic) |
| 128-px grid patches per image (ign / met / sed) | 220 / 213 / 129 | 48 / 48 / 29 |

3.597 removes the upsampling, but the images it makes too small are mostly sedimentary, and it
drops 6 of the 47 validation sections. That would bias both training and the main validation metric.
Kept 1.77.

### Magnification confound (new)

| class | 50 µm | 100 µm | 200 µm | 500 µm |
|---|---:|---:|---:|---:|
| igneous | 0 | 0 | 24 | 95 |
| metamorphic | 0 | 6 | 26 | 85 |
| sedimentary | 3 | 19 | 27 | 34 |

Sedimentary sections were photographed at higher magnification much more often. Resampling
to one µm/px equalizes pixel size but not field of view or sharpness. High-magnification images are
shrunk and cover a smaller area; low-magnification ones are enlarged and look blurrier. Image
size or blur could become a class cue.

**Status: the CNN experiments could not run.** Every training command failed before the first
epoch because `notes/processed.csv` (output of `10_preprocess.py`) does not exist. Only the
original-image gate baseline (step 3, first half) produced results.

Repo state for every command: commit `5b9db20`, no uncommitted changes to tracked files.

## The blocker

- `rockclass.train.load_tables()` starts with `pd.read_csv("notes/processed.csv")`. The file is missing.
- The committed `configs/data.yaml` has `scale.target_um_per_px: null`. With a null target,
  `10_preprocess.py` prints candidate targets and exits without resampling. So resampling has
  not been run in this copy of the repo, or its outputs (`notes/processed.csv` and
  `data/processed/`) were made somewhere else and not kept.
- The fix is to choose a target, set it in `configs/data.yaml` and run `10_preprocess.py`.
  That needs a config edit and writes to `data/`, both forbidden by tonight's rules, so I did not
  attempt it. No other non-code fix applies: `--set` only changes the run config, not
  `data.yaml`, and the missing file can only be produced by script 10.

## Step 1: timing (failed, skipped)

`python scripts/train_cnn.py --config configs/train/cnn_base.yaml --set train.epochs=3 --set run_name=timing`

```
Traceback (last lines):
  File ".../pandas/io/common.py", line 954, in get_handle
    handle = open(handle, ioargs.mode)
FileNotFoundError: [Errno 2] No such file or directory: 'notes/processed.csv'
```

Seconds per epoch: not measured. GPU (`nvidia-smi` before the runs): RTX 4070,
2104 / 12282 MiB used, 4 % utilization, i.e. idle. No training reached the GPU.

## Step 2: AMP check (failed, skipped)

| run | settings | result |
|---|---|---|
| fp32 | seed=0, train.amp=false | FileNotFoundError: notes/processed.csv |
| amp | seed=0, train.amp=true | FileNotFoundError: notes/processed.csv |

Decision: no comparison possible. The remaining attempts used the config default
`train.amp=false`.

## Step 3: gate baselines

`python scripts/12_section_baselines.py` ran (exit 0) and wrote `results/section_baselines.md`.
C for logistic regression is chosen by CV on the training folds only, and scores are on the 47
validation sections.

| features | modality | model | image bal acc | image macro-F1 | section bal acc | val sections |
|---|---|---|---:|---:|---:|---:|
| original | XPL | logreg P(k) (C=316) | 0.610 | 0.604 | 0.650 | 47 |
| original | XPL | HGB P(k)+color | 0.749 | 0.752 | **0.794** | 47 |
| original | all | logreg P(k) (C=316) | 0.628 | 0.623 | 0.650 | 47 |
| original | all | HGB P(k)+color | 0.765 | 0.771 | 0.729 | 47 |

`python scripts/12_section_baselines.py --processed`: **failed** with the same
`FileNotFoundError: notes/processed.csv`.

**Gate comparison (best CNN vs XPL baseline rows):** not possible, because there is no CNN result.
The bar a CNN would need to clear is XPL HGB P(k)+color at section bal acc 0.794
(logreg P(k): 0.650). Keep in mind that P(k) features identify the camera (balanced acc 0.973),
so part of the HGB score may be camera, not rock.

## Steps 4-8 (all failed or skipped)

Each command was run once with the config defaults, because no "best" value exists from the
earlier steps. Every one failed with `FileNotFoundError: notes/processed.csv` before training.

| step | command / runs | result |
|---|---|---|
| 4 LR sweep | `sweep_cnn.py --name lr --grid train.lr=1e-4,3e-4,1e-3,3e-3 --set train.epochs=15` | failed on first run (lr=1e-4) |
| 5 regularization | `sweep_cnn.py --name reg --grid train.weight_decay=1e-5,1e-4,1e-3 --grid model.dropout=0.0,0.2,0.5` | failed on first run |
| 6 patch size | patch128, patch224, patch384 (patch_size = eval_stride) | all 3 failed |
| 7 augmentation | aug_none, aug_geo, aug_geo_photo | all 3 failed |
| 8 seeds | none | skipped: no "best two configurations" exist |

No results were written to `results/runs.csv`. There are no best epochs, accuracies or NLLs to tabulate.

**Patch physical widths (step 6):** cannot be computed, because `scale.target_um_per_px` is null.
Once it is set, the widths are 128, 224 and 384 × target_um_per_px µm.
`images_too_small`: never reached.

## Files touched tonight

- Created: this report, `results/section_baselines.md` (written by script 12).
- Each failed run created an empty folder under `runs/` (git-ignored). I removed those 11
  empty folders (with `rmdir`, which only removes empty folders), so your reruns keep their plain
  names. `runs/dummy` was already there and is untouched.
- No tracked file was changed, nothing under `data/` was read or written, no git commands were
  run other than read-only ones inside `train.py`, and no packages were installed.

## Questions for the morning

1. **Was `10_preprocess.py` run somewhere else?** The note said resampling was finished, but in
   this repo `target_um_per_px` is null and `notes/processed.csv` is missing. If it was run with a
   target that was never committed, set that value in `configs/data.yaml` and commit it, so
   the resampled images can be traced back to a config.
2. **Which target µm/px?** `python scripts/10_preprocess.py` with a null target prints a table of
   candidate targets and how many images each would upsample. That choice also sets each
   patch size's physical width.
3. **Were the sanity checks (`11_sanity_checks.py`) run in this repo?** They also go through
   `load_tables()`, so they would have needed `notes/processed.csv` too.
4. **The "all" vs "XPL" gap:** HGB P(k)+color scores 0.794 at section level on XPL but 0.729 on all
   images, although its image-level score is higher on "all". That may be worth a look once
   the CNN runs.
5. **A third resolution:** a check earlier today found one image at 1920x1536
   (变25透闪石大理岩2-4.jpg, train split). CLAUDE.md lists two cameras.

## To resume

1. Choose `scale.target_um_per_px`, set it in `configs/data.yaml`, commit.
2. `python scripts/10_preprocess.py` (writes `notes/processed.csv` and `data/processed/`).
3. `python scripts/11_sanity_checks.py --config configs/train/cnn_base.yaml`.
4. Rerun this plan from step 1.
