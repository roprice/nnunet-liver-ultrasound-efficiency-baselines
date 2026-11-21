# Relative noise-floor sweep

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
