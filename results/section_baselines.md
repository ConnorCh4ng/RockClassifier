## Section-level baselines (train -> val), original P(k)

| features   | modality   | model               |   image_bal_acc |   image_macro_f1 |   section_bal_acc |   n_val_sections |
|:-----------|:-----------|:--------------------|----------------:|-----------------:|------------------:|-----------------:|
| original   | XPL        | logreg P(k) (C=316) |           0.61  |            0.604 |             0.65  |               47 |
| original   | XPL        | HGB P(k)+color      |           0.749 |            0.752 |             0.794 |               47 |
| original   | all        | logreg P(k) (C=316) |           0.628 |            0.623 |             0.65  |               47 |
| original   | all        | HGB P(k)+color      |           0.765 |            0.771 |             0.729 |               47 |


