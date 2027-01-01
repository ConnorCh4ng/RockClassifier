## Baselines (grouped 5-fold CV on train+val)

| model                                 |   acc |   bal_acc |   macro_f1 |   f1_fold_sd |   n_images | f1_ci          |
|:--------------------------------------|------:|----------:|-----------:|-------------:|-----------:|:---------------|
| majority                              | 0.364 |     0.327 |      0.275 |        0.002 |       2221 | [0.236, 0.317] |
| logreg P(k) (C=1e+03)                 | 0.683 |     0.676 |      0.676 |        0.041 |       2221 | [0.629, 0.718] |
| HGB P(k)                              | 0.661 |     0.636 |      0.639 |        0.048 |       2221 | [0.602, 0.675] |
| HGB P(k)+color                        | 0.767 |     0.756 |      0.759 |        0.035 |       2221 | [0.720, 0.792] |
| HGB metadata only                     | 0.483 |     0.484 |      0.481 |        0.068 |       2221 | [0.442, 0.518] |
| HGB resolution only                   | 0.38  |     0.443 |      0.315 |        0.067 |       2221 | [0.271, 0.357] |
| HGB color only                        | 0.608 |     0.599 |      0.601 |        0.038 |       2221 | [0.558, 0.641] |
| logreg P(k), 1280x1024 only (C=1e+03) | 0.654 |     0.631 |      0.633 |        0.031 |       1924 | [0.591, 0.675] |

### Per-class recall, logreg P(k) (C=1e+03)

| class       |   recall |   ci_lo |   ci_hi |   n_images |   n_sections |
|:------------|---------:|--------:|--------:|-----------:|-------------:|
| igneous     |    0.791 |   0.707 |   0.86  |        824 |          103 |
| metamorphic |    0.619 |   0.549 |   0.683 |        824 |          103 |
| sedimentary |    0.618 |   0.535 |   0.694 |        573 |           72 |

image-level split macro-F1: 0.701 vs grouped: 0.676

camera (high- vs low-res) predictable from P(k): balanced accuracy 0.973
