# Relative noise-floor sweep

## Full-data malignant test comparison (Experiment 02, final 150 epochs)

Training-set size 588; the same 147 test images are evaluated by each of five fold models (735 rows). Values are mean ± sample SD across five folds. Detection uses 87 malignant images per fold; localization FP/image counts uncredited components across all 147 test images (87 malignant, 40 benign, 20 normal). FP/normal image is the fraction of 20 normal images with any retained mass prediction, shared by all criteria. Presence FP/image is N/A.

This comparison is test-informed, not independent validation of floor selection. The following sweeps provide context for the candidate floors.

| Criterion | Detection rate (0.0003) | FP/image (0.0003) | FP/normal image (0.0003) | Detection rate (0.0002) | FP/image (0.0002) | FP/normal image (0.0002) |
|---|---|---|---|---|---|---|
| Presence | 0.956 ± 0.010 | N/A | 0.150 ± 0.100 | 0.959 ± 0.013 | N/A | 0.170 ± 0.084 |
| Overlap >0 | 0.940 ± 0.015 | 0.107 ± 0.038 | 0.150 ± 0.100 | 0.940 ± 0.015 | 0.120 ± 0.031 | 0.170 ± 0.084 |
| Overlap >0.2 | 0.899 ± 0.015 | 0.177 ± 0.043 | 0.150 ± 0.100 | 0.899 ± 0.015 | 0.190 ± 0.039 | 0.170 ± 0.084 |
| Overlap >0.5 | 0.802 ± 0.019 | 0.263 ± 0.046 | 0.150 ± 0.100 | 0.802 ± 0.019 | 0.278 ± 0.045 | 0.170 ± 0.084 |
| Centroid 0.25 | 0.851 ± 0.022 | 0.214 ± 0.043 | 0.150 ± 0.100 | 0.851 ± 0.022 | 0.227 ± 0.040 | 0.170 ± 0.084 |
| Centroid 0.5 | 0.910 ± 0.015 | 0.140 ± 0.034 | 0.150 ± 0.100 | 0.910 ± 0.015 | 0.152 ± 0.031 | 0.170 ± 0.084 |
| Centroid 1.0 | 0.936 ± 0.010 | 0.105 ± 0.035 | 0.150 ± 0.100 | 0.936 ± 0.010 | 0.116 ± 0.030 | 0.170 ± 0.084 |

## Out-of-fold validation sweep (150 epochs, full development pool)

Experiment 02 final-checkpoint predictions for 588 development images (508 mass-present, 80 normal), each evaluated only by its held-out fold model.

| Fraction | AUL average (px) | Triage lost | Centroid 0.25 lost | Centroid 0.5 lost | Centroid 1.0 lost | Overlap >0 lost | Overlap >0.2 lost | Overlap >0.5 lost | Normal FP images | Normal FP components |
|------:|------:|------:|------:|------:|------:|------:|------:|------:|------:|------:|
| 0.00000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 | 13 |
| 0.00005 | 30 | 1 | 0 | 1 | 1 | 1 | 0 | 0 | 11 | 13 |
| 0.00010 | 60 | 4 | 1 | 4 | 5 | 5 | 0 | 0 | 10 | 11 |
| 0.00020 | 120 | 8 | 3 | 6 | 8 | 7 | 0 | 0 | 9 | 9 |
| 0.00030 | 181 | 11 | 4 | 8 | 11 | 10 | 1 | 0 | 9 | 9 |
| 0.00040 | 241 | 15 | 6 | 11 | 13 | 12 | 1 | 0 | 8 | 8 |
| 0.00050 | 301 | 19 | 7 | 13 | 16 | 14 | 1 | 0 | 7 | 7 |

Lost counts are unique mass-present images detected without filtering but missed at the candidate floor, per criterion. Normal FP images counts normal images with any retained mass prediction; normal FP components counts all retained mass components on those images. Lower FP counts indicate greater false-positive removal.

Unfiltered detections: Triage 462/508, Centroid 0.25 371/508, Centroid 0.5 420/508, Centroid 1.0 439/508, Overlap >0 437/508, Overlap >0.2 390/508, Overlap >0.5 332/508.

The AUL-average column uses the mean development-image area of 603,354 px. Filtering uses each image's actual area, with the pixel threshold rounded down and 8-connected components at or above that threshold retained. This sweep does not change the selected floor.

## Pooled normal FP rate (0.0003 floor, n=100)

Pools the 20 held-out test normals with the 80 out-of-fold validation normals. Each OOF normal was predicted by the single fold that excluded it from training; every fold predicts all test normals. Per fold, the rate is (test FPs + that fold's OOF FPs) / (test normals + that fold's OOF normals). A normal image is flagged if it has any retained mass prediction, so the rate is shared by all criteria.

| Fold | Test FP images | OOF FP images | Pooled FP rate |
|------:|------:|------:|------:|
| 0 | 3/20 | 0/16 | 0.083 |
| 1 | 5/20 | 2/16 | 0.194 |
| 2 | 5/20 | 0/16 | 0.139 |
| 3 | 1/20 | 4/16 | 0.139 |
| 4 | 1/20 | 3/16 | 0.111 |

Test-only FP rate: 0.150 ± 0.100. Pooled FP rate: 0.133 ± 0.041 (mean ± sample SD across five folds).

## Existing internal test sweep

Dataset snapshot `eb8bd31e22f0` (schema version 5).

| Fraction | AUL average (px) | Triage | Centroid 0.25 | Centroid 0.5 | Centroid 1.0 | Overlap >0 | Overlap >0.2 | Overlap >0.5 |
|------:|------:|------:|------:|------:|------:|------:|------:|------:|
| 0.00005 | 29 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.00010 | 58 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.00020 | 117 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.00030 | 176 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.00040 | 235 | 26 | 11 | 22 | 22 | 22 | 3 | 0 |
| 0.00050 | 294 | 51 | 27 | 42 | 42 | 41 | 12 | 3 |

Each row is a candidate noise floor as a fraction of image area. Values are counts of mass-present test cases detected under the selected floor (0.0003) that are missed under the candidate, per detection criterion.

The AUL-average column converts each fraction to pixels using the mean test-image area of 589,926 px.
