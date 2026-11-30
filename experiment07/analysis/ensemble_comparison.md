# Experiment 07: five-fold ensembling ablation of experiment 02

Experiment 02 models (seed 42, 150 epochs, final checkpoints) for pools 588, 294, 147, 74; 147 held-out AUL images (87 malignant, 40 benign, 20 normal). Ensembles use nnU-Net's default `-f 0 1 2 3 4` (fold logits averaged, then argmax) on Apple MPS with experiment 05's settings. Single-fold baselines: frozen predictions dataset snapshot `eb8bd31e22f0` (experiment 02, CUDA).

Single-fold columns are mean ± sample SD across the five fold models (between-model variability, not a confidence interval). Ensemble and difference intervals are 95% percentile bootstraps over images (10,000 resamples, seed 42), conditional on the trained models. Difference = ensemble − mean of the five single-fold models, paired by image.

## Pre-specified success rule

Malignant-mass detection. Net = detection rate − false-positive rate on normal images. A metric improves if the ensemble net is at least 0.03 above experiment 02's and the ensemble detection rate is no lower.

| Pool | Metric | Exp 02 detection | Exp 02 FP/normal | Exp 02 net | Ensemble detection | Ensemble FP/normal | Ensemble net | Net gain | Improved |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 588 | presence-based | 0.956 | 0.150 | 0.806 | 0.943 | 0.150 | 0.793 | -0.014 | no |
| 588 | overlap IoU > 0 | 0.940 | 0.150 | 0.790 | 0.943 | 0.150 | 0.793 | +0.002 | no |
| 588 | centroid ≤ 1.0 deq | 0.936 | 0.150 | 0.786 | 0.931 | 0.150 | 0.781 | -0.005 | no |
| 294 | presence-based | 0.915 | 0.200 | 0.715 | 0.920 | 0.100 | 0.820 | +0.105 | yes |
| 294 | overlap IoU > 0 | 0.890 | 0.200 | 0.690 | 0.874 | 0.100 | 0.774 | +0.084 | no |
| 294 | centroid ≤ 1.0 deq | 0.890 | 0.200 | 0.690 | 0.897 | 0.100 | 0.797 | +0.107 | yes |
| 147 | presence-based | 0.880 | 0.270 | 0.610 | 0.874 | 0.250 | 0.624 | +0.013 | no |
| 147 | overlap IoU > 0 | 0.839 | 0.270 | 0.569 | 0.851 | 0.250 | 0.601 | +0.031 | yes |
| 147 | centroid ≤ 1.0 deq | 0.839 | 0.270 | 0.569 | 0.862 | 0.250 | 0.612 | +0.043 | yes |
| 74 | presence-based | 0.908 | 0.330 | 0.578 | 0.885 | 0.100 | 0.785 | +0.207 | no |
| 74 | overlap IoU > 0 | 0.851 | 0.330 | 0.521 | 0.851 | 0.100 | 0.751 | +0.230 | yes |
| 74 | centroid ≤ 1.0 deq | 0.809 | 0.330 | 0.479 | 0.816 | 0.100 | 0.716 | +0.237 | yes |

**6 of 12 metrics improved; 7 required: not a success.**

## Pool 588

| Metric | Images | Single-fold mean ± SD | Ensemble [95% CI] | Difference [95% paired CI] |
|---|---:|---|---|---|
| malignant detection, presence | 87 | 0.956 ± 0.010 | 0.943 [0.885, 0.989] | -0.014 [-0.048, 0.011] |
| malignant detection, overlap_iou_00 | 87 | 0.940 ± 0.015 | 0.943 [0.885, 0.989] | +0.002 [-0.023, 0.028] |
| malignant detection, overlap_iou_02 | 87 | 0.899 ± 0.015 | 0.908 [0.839, 0.966] | +0.009 [-0.018, 0.037] |
| malignant detection, overlap_iou_05 | 87 | 0.802 ± 0.019 | 0.839 [0.759, 0.908] | +0.037 [0.007, 0.069] |
| malignant detection, centroid_deq_025 | 87 | 0.851 ± 0.022 | 0.885 [0.816, 0.943] | +0.034 [0.007, 0.062] |
| malignant detection, centroid_deq_050 | 87 | 0.910 ± 0.015 | 0.908 [0.839, 0.966] | -0.002 [-0.023, 0.018] |
| malignant detection, centroid_deq_100 | 87 | 0.936 ± 0.010 | 0.931 [0.874, 0.977] | -0.005 [-0.025, 0.014] |
| benign detection, presence | 40 | 0.725 ± 0.018 | 0.675 [0.525, 0.825] | -0.050 [-0.115, 0.010] |
| benign detection, overlap_iou_00 | 40 | 0.665 ± 0.022 | 0.650 [0.500, 0.800] | -0.015 [-0.075, 0.040] |
| benign detection, overlap_iou_02 | 40 | 0.575 ± 0.047 | 0.650 [0.500, 0.800] | +0.075 [0.015, 0.145] |
| benign detection, overlap_iou_05 | 40 | 0.470 ± 0.054 | 0.525 [0.375, 0.675] | +0.055 [-0.035, 0.145] |
| benign detection, centroid_deq_025 | 40 | 0.535 ± 0.038 | 0.600 [0.450, 0.750] | +0.065 [-0.020, 0.150] |
| benign detection, centroid_deq_050 | 40 | 0.625 ± 0.025 | 0.650 [0.500, 0.800] | +0.025 [-0.050, 0.100] |
| benign detection, centroid_deq_100 | 40 | 0.660 ± 0.022 | 0.650 [0.500, 0.800] | -0.010 [-0.080, 0.055] |
| combined detection, presence | 127 | 0.883 ± 0.007 | 0.858 [0.795, 0.913] | -0.025 [-0.055, 0.002] |
| combined detection, overlap_iou_00 | 127 | 0.854 ± 0.011 | 0.850 [0.787, 0.906] | -0.003 [-0.028, 0.020] |
| combined detection, overlap_iou_02 | 127 | 0.797 ± 0.022 | 0.827 [0.764, 0.890] | +0.030 [0.003, 0.058] |
| combined detection, overlap_iou_05 | 127 | 0.698 ± 0.028 | 0.740 [0.661, 0.811] | +0.043 [0.006, 0.079] |
| combined detection, centroid_deq_025 | 127 | 0.751 ± 0.023 | 0.795 [0.724, 0.858] | +0.044 [0.011, 0.077] |
| combined detection, centroid_deq_050 | 127 | 0.820 ± 0.012 | 0.827 [0.756, 0.890] | +0.006 [-0.020, 0.035] |
| combined detection, centroid_deq_100 | 127 | 0.849 ± 0.012 | 0.843 [0.780, 0.906] | -0.006 [-0.031, 0.019] |
| FP components/image, overlap_iou_00 | 147 | 0.107 ± 0.038 | 0.048 [0.014, 0.088] | -0.060 [-0.095, -0.024] |
| FP components/image, overlap_iou_02 | 147 | 0.177 ± 0.043 | 0.068 [0.027, 0.116] | -0.109 [-0.158, -0.060] |
| FP components/image, overlap_iou_05 | 147 | 0.263 ± 0.046 | 0.143 [0.088, 0.204] | -0.120 [-0.174, -0.067] |
| FP components/image, centroid_deq_025 | 147 | 0.214 ± 0.043 | 0.095 [0.048, 0.150] | -0.118 [-0.165, -0.072] |
| FP components/image, centroid_deq_050 | 147 | 0.140 ± 0.034 | 0.068 [0.027, 0.116] | -0.072 [-0.107, -0.035] |
| FP components/image, centroid_deq_100 | 147 | 0.105 ± 0.035 | 0.054 [0.020, 0.102] | -0.050 [-0.084, -0.015] |
| unmatched components/image | 147 | 0.107 ± 0.038 | 0.048 [0.014, 0.088] | -0.060 [-0.095, -0.024] |
| FP rate on normal images | 20 | 0.150 ± 0.100 | 0.150 [0.000, 0.300]; Wilson [0.052, 0.360] | -0.000 [-0.080, 0.080] |
| liver Dice | 147 | 0.897 ± 0.002 | 0.901 [0.888, 0.914] | +0.004 [0.003, 0.005] |
| malignant mass Dice | 87 | 0.755 ± 0.011 | 0.774 [0.717, 0.824] | +0.019 [0.009, 0.030] |
| benign mass Dice | 40 | 0.449 ± 0.030 | 0.488 [0.370, 0.603] | +0.039 [0.004, 0.078] |
| combined mass Dice | 127 | 0.659 ± 0.015 | 0.684 [0.625, 0.740] | +0.026 [0.013, 0.040] |

## Pool 294

| Metric | Images | Single-fold mean ± SD | Ensemble [95% CI] | Difference [95% paired CI] |
|---|---:|---|---|---|
| malignant detection, presence | 87 | 0.915 ± 0.010 | 0.920 [0.862, 0.966] | +0.005 [-0.016, 0.025] |
| malignant detection, overlap_iou_00 | 87 | 0.890 ± 0.015 | 0.874 [0.793, 0.943] | -0.016 [-0.055, 0.016] |
| malignant detection, overlap_iou_02 | 87 | 0.805 ± 0.027 | 0.793 [0.701, 0.874] | -0.011 [-0.048, 0.025] |
| malignant detection, overlap_iou_05 | 87 | 0.644 ± 0.016 | 0.678 [0.575, 0.770] | +0.034 [-0.005, 0.076] |
| malignant detection, centroid_deq_025 | 87 | 0.724 ± 0.022 | 0.736 [0.644, 0.828] | +0.011 [-0.028, 0.051] |
| malignant detection, centroid_deq_050 | 87 | 0.860 ± 0.015 | 0.862 [0.782, 0.931] | +0.002 [-0.034, 0.037] |
| malignant detection, centroid_deq_100 | 87 | 0.890 ± 0.015 | 0.897 [0.828, 0.954] | +0.007 [-0.018, 0.030] |
| benign detection, presence | 40 | 0.595 ± 0.033 | 0.550 [0.400, 0.700] | -0.045 [-0.115, 0.015] |
| benign detection, overlap_iou_00 | 40 | 0.540 ± 0.029 | 0.525 [0.375, 0.675] | -0.015 [-0.070, 0.045] |
| benign detection, overlap_iou_02 | 40 | 0.460 ± 0.038 | 0.500 [0.350, 0.650] | +0.040 [-0.015, 0.100] |
| benign detection, overlap_iou_05 | 40 | 0.305 ± 0.037 | 0.350 [0.200, 0.500] | +0.045 [-0.010, 0.105] |
| benign detection, centroid_deq_025 | 40 | 0.415 ± 0.029 | 0.475 [0.325, 0.625] | +0.060 [-0.010, 0.135] |
| benign detection, centroid_deq_050 | 40 | 0.495 ± 0.027 | 0.500 [0.350, 0.650] | +0.005 [-0.050, 0.065] |
| benign detection, centroid_deq_100 | 40 | 0.540 ± 0.029 | 0.525 [0.375, 0.675] | -0.015 [-0.065, 0.040] |
| combined detection, presence | 127 | 0.814 ± 0.014 | 0.803 [0.732, 0.866] | -0.011 [-0.038, 0.014] |
| combined detection, overlap_iou_00 | 127 | 0.780 ± 0.018 | 0.764 [0.685, 0.835] | -0.016 [-0.046, 0.014] |
| combined detection, overlap_iou_02 | 127 | 0.696 ± 0.023 | 0.701 [0.622, 0.780] | +0.005 [-0.027, 0.036] |
| combined detection, overlap_iou_05 | 127 | 0.537 ± 0.014 | 0.575 [0.488, 0.661] | +0.038 [0.006, 0.071] |
| combined detection, centroid_deq_025 | 127 | 0.627 ± 0.023 | 0.654 [0.575, 0.740] | +0.027 [-0.008, 0.063] |
| combined detection, centroid_deq_050 | 127 | 0.745 ± 0.016 | 0.748 [0.669, 0.819] | +0.003 [-0.027, 0.033] |
| combined detection, centroid_deq_100 | 127 | 0.780 ± 0.012 | 0.780 [0.709, 0.850] | -0.000 [-0.024, 0.024] |
| FP components/image, overlap_iou_00 | 147 | 0.152 ± 0.045 | 0.102 [0.054, 0.156] | -0.050 [-0.093, -0.011] |
| FP components/image, overlap_iou_02 | 147 | 0.271 ± 0.050 | 0.184 [0.116, 0.259] | -0.087 [-0.150, -0.024] |
| FP components/image, overlap_iou_05 | 147 | 0.408 ± 0.032 | 0.293 [0.211, 0.381] | -0.116 [-0.178, -0.054] |
| FP components/image, centroid_deq_025 | 147 | 0.329 ± 0.044 | 0.224 [0.150, 0.306] | -0.105 [-0.162, -0.048] |
| FP components/image, centroid_deq_050 | 147 | 0.186 ± 0.042 | 0.116 [0.068, 0.177] | -0.071 [-0.112, -0.034] |
| FP components/image, centroid_deq_100 | 147 | 0.140 ± 0.041 | 0.082 [0.034, 0.136] | -0.059 [-0.098, -0.020] |
| unmatched components/image | 147 | 0.152 ± 0.045 | 0.102 [0.054, 0.156] | -0.050 [-0.093, -0.011] |
| FP rate on normal images | 20 | 0.200 ± 0.071 | 0.100 [0.000, 0.250]; Wilson [0.028, 0.301] | -0.100 [-0.210, 0.000] |
| liver Dice | 147 | 0.885 ± 0.001 | 0.889 [0.873, 0.903] | +0.004 [0.002, 0.005] |
| malignant mass Dice | 87 | 0.644 ± 0.009 | 0.656 [0.587, 0.723] | +0.013 [-0.003, 0.029] |
| benign mass Dice | 40 | 0.334 ± 0.039 | 0.361 [0.248, 0.479] | +0.027 [-0.004, 0.062] |
| combined mass Dice | 127 | 0.546 ± 0.015 | 0.563 [0.500, 0.627] | +0.017 [0.003, 0.033] |

## Pool 147

| Metric | Images | Single-fold mean ± SD | Ensemble [95% CI] | Difference [95% paired CI] |
|---|---:|---|---|---|
| malignant detection, presence | 87 | 0.880 ± 0.019 | 0.874 [0.804, 0.943] | -0.007 [-0.030, 0.014] |
| malignant detection, overlap_iou_00 | 87 | 0.839 ± 0.008 | 0.851 [0.770, 0.920] | +0.011 [-0.016, 0.039] |
| malignant detection, overlap_iou_02 | 87 | 0.747 ± 0.045 | 0.782 [0.690, 0.862] | +0.034 [-0.002, 0.074] |
| malignant detection, overlap_iou_05 | 87 | 0.568 ± 0.026 | 0.609 [0.506, 0.713] | +0.041 [-0.000, 0.083] |
| malignant detection, centroid_deq_025 | 87 | 0.662 ± 0.033 | 0.713 [0.621, 0.805] | +0.051 [0.007, 0.094] |
| malignant detection, centroid_deq_050 | 87 | 0.798 ± 0.015 | 0.839 [0.759, 0.908] | +0.041 [0.009, 0.074] |
| malignant detection, centroid_deq_100 | 87 | 0.839 ± 0.022 | 0.862 [0.782, 0.931] | +0.023 [-0.005, 0.051] |
| benign detection, presence | 40 | 0.580 ± 0.067 | 0.525 [0.375, 0.675] | -0.055 [-0.125, 0.015] |
| benign detection, overlap_iou_00 | 40 | 0.470 ± 0.065 | 0.475 [0.325, 0.625] | +0.005 [-0.050, 0.060] |
| benign detection, overlap_iou_02 | 40 | 0.385 ± 0.076 | 0.350 [0.200, 0.500] | -0.035 [-0.095, 0.030] |
| benign detection, overlap_iou_05 | 40 | 0.250 ± 0.035 | 0.275 [0.150, 0.425] | +0.025 [-0.025, 0.080] |
| benign detection, centroid_deq_025 | 40 | 0.360 ± 0.045 | 0.375 [0.225, 0.525] | +0.015 [-0.040, 0.075] |
| benign detection, centroid_deq_050 | 40 | 0.430 ± 0.074 | 0.450 [0.300, 0.600] | +0.020 [-0.055, 0.105] |
| benign detection, centroid_deq_100 | 40 | 0.475 ± 0.059 | 0.450 [0.300, 0.600] | -0.025 [-0.100, 0.045] |
| combined detection, presence | 127 | 0.786 ± 0.033 | 0.764 [0.685, 0.835] | -0.022 [-0.049, 0.005] |
| combined detection, overlap_iou_00 | 127 | 0.723 ± 0.020 | 0.732 [0.654, 0.811] | +0.009 [-0.016, 0.035] |
| combined detection, overlap_iou_02 | 127 | 0.633 ± 0.043 | 0.646 [0.559, 0.732] | +0.013 [-0.019, 0.046] |
| combined detection, overlap_iou_05 | 127 | 0.468 ± 0.027 | 0.504 [0.417, 0.591] | +0.036 [0.003, 0.071] |
| combined detection, centroid_deq_025 | 127 | 0.567 ± 0.036 | 0.606 [0.520, 0.693] | +0.039 [0.005, 0.074] |
| combined detection, centroid_deq_050 | 127 | 0.682 ± 0.032 | 0.717 [0.638, 0.795] | +0.035 [0.002, 0.068] |
| combined detection, centroid_deq_100 | 127 | 0.724 ± 0.032 | 0.732 [0.654, 0.811] | +0.008 [-0.020, 0.036] |
| FP components/image, overlap_iou_00 | 147 | 0.245 ± 0.028 | 0.129 [0.075, 0.190] | -0.116 [-0.166, -0.071] |
| FP components/image, overlap_iou_02 | 147 | 0.378 ± 0.033 | 0.279 [0.197, 0.367] | -0.099 [-0.161, -0.039] |
| FP components/image, overlap_iou_05 | 147 | 0.521 ± 0.017 | 0.401 [0.299, 0.510] | -0.120 [-0.184, -0.056] |
| FP components/image, centroid_deq_025 | 147 | 0.434 ± 0.025 | 0.313 [0.231, 0.401] | -0.121 [-0.182, -0.061] |
| FP components/image, centroid_deq_050 | 147 | 0.293 ± 0.037 | 0.156 [0.095, 0.224] | -0.136 [-0.181, -0.097] |
| FP components/image, centroid_deq_100 | 147 | 0.210 ± 0.029 | 0.122 [0.068, 0.184] | -0.087 [-0.124, -0.053] |
| unmatched components/image | 147 | 0.245 ± 0.028 | 0.129 [0.075, 0.190] | -0.116 [-0.166, -0.071] |
| FP rate on normal images | 20 | 0.270 ± 0.045 | 0.250 [0.100, 0.450]; Wilson [0.112, 0.469] | -0.020 [-0.150, 0.090] |
| liver Dice | 147 | 0.871 ± 0.005 | 0.876 [0.858, 0.893] | +0.005 [0.004, 0.007] |
| malignant mass Dice | 87 | 0.572 ± 0.014 | 0.596 [0.523, 0.665] | +0.024 [0.011, 0.037] |
| benign mass Dice | 40 | 0.276 ± 0.042 | 0.264 [0.158, 0.377] | -0.012 [-0.043, 0.016] |
| combined mass Dice | 127 | 0.479 ± 0.022 | 0.491 [0.425, 0.557] | +0.013 [-0.001, 0.025] |

## Pool 74

| Metric | Images | Single-fold mean ± SD | Ensemble [95% CI] | Difference [95% paired CI] |
|---|---:|---|---|---|
| malignant detection, presence | 87 | 0.908 ± 0.076 | 0.885 [0.816, 0.943] | -0.023 [-0.064, 0.014] |
| malignant detection, overlap_iou_00 | 87 | 0.851 ± 0.062 | 0.851 [0.770, 0.920] | -0.000 [-0.039, 0.037] |
| malignant detection, overlap_iou_02 | 87 | 0.607 ± 0.062 | 0.621 [0.517, 0.724] | +0.014 [-0.034, 0.062] |
| malignant detection, overlap_iou_05 | 87 | 0.366 ± 0.055 | 0.414 [0.310, 0.517] | +0.048 [0.002, 0.097] |
| malignant detection, centroid_deq_025 | 87 | 0.506 ± 0.041 | 0.517 [0.414, 0.621] | +0.011 [-0.032, 0.057] |
| malignant detection, centroid_deq_050 | 87 | 0.710 ± 0.055 | 0.747 [0.655, 0.839] | +0.037 [-0.021, 0.094] |
| malignant detection, centroid_deq_100 | 87 | 0.809 ± 0.048 | 0.816 [0.736, 0.897] | +0.007 [-0.041, 0.055] |
| benign detection, presence | 40 | 0.625 ± 0.116 | 0.525 [0.375, 0.675] | -0.100 [-0.210, 0.005] |
| benign detection, overlap_iou_00 | 40 | 0.385 ± 0.105 | 0.275 [0.150, 0.425] | -0.110 [-0.190, -0.030] |
| benign detection, overlap_iou_02 | 40 | 0.215 ± 0.080 | 0.225 [0.100, 0.350] | +0.010 [-0.045, 0.070] |
| benign detection, overlap_iou_05 | 40 | 0.125 ± 0.025 | 0.125 [0.025, 0.225] | +0.000 [-0.035, 0.040] |
| benign detection, centroid_deq_025 | 40 | 0.155 ± 0.045 | 0.150 [0.050, 0.275] | -0.005 [-0.055, 0.040] |
| benign detection, centroid_deq_050 | 40 | 0.275 ± 0.073 | 0.200 [0.075, 0.325] | -0.075 [-0.150, -0.010] |
| benign detection, centroid_deq_100 | 40 | 0.360 ± 0.078 | 0.275 [0.150, 0.425] | -0.085 [-0.160, -0.010] |
| combined detection, presence | 127 | 0.819 ± 0.088 | 0.772 [0.701, 0.843] | -0.047 [-0.091, -0.006] |
| combined detection, overlap_iou_00 | 127 | 0.704 ± 0.069 | 0.669 [0.583, 0.748] | -0.035 [-0.072, 0.002] |
| combined detection, overlap_iou_02 | 127 | 0.483 ± 0.061 | 0.496 [0.409, 0.583] | +0.013 [-0.025, 0.050] |
| combined detection, overlap_iou_05 | 127 | 0.290 ± 0.035 | 0.323 [0.244, 0.409] | +0.033 [-0.000, 0.069] |
| combined detection, centroid_deq_025 | 127 | 0.395 ± 0.034 | 0.402 [0.315, 0.488] | +0.006 [-0.030, 0.041] |
| combined detection, centroid_deq_050 | 127 | 0.573 ± 0.048 | 0.575 [0.488, 0.661] | +0.002 [-0.044, 0.047] |
| combined detection, centroid_deq_100 | 127 | 0.668 ± 0.053 | 0.646 [0.559, 0.732] | -0.022 [-0.061, 0.019] |
| FP components/image, overlap_iou_00 | 147 | 0.429 ± 0.089 | 0.293 [0.197, 0.388] | -0.136 [-0.216, -0.056] |
| FP components/image, overlap_iou_02 | 147 | 0.695 ± 0.095 | 0.483 [0.361, 0.612] | -0.212 [-0.305, -0.121] |
| FP components/image, overlap_iou_05 | 147 | 0.863 ± 0.118 | 0.633 [0.497, 0.769] | -0.230 [-0.325, -0.137] |
| FP components/image, centroid_deq_025 | 147 | 0.770 ± 0.110 | 0.565 [0.435, 0.694] | -0.205 [-0.299, -0.112] |
| FP components/image, centroid_deq_050 | 147 | 0.565 ± 0.086 | 0.381 [0.279, 0.497] | -0.184 [-0.265, -0.102] |
| FP components/image, centroid_deq_100 | 147 | 0.400 ± 0.090 | 0.245 [0.163, 0.327] | -0.155 [-0.222, -0.093] |
| unmatched components/image | 147 | 0.429 ± 0.089 | 0.293 [0.197, 0.388] | -0.136 [-0.216, -0.056] |
| FP rate on normal images | 20 | 0.330 ± 0.097 | 0.100 [0.000, 0.250]; Wilson [0.028, 0.301] | -0.230 [-0.360, -0.100] |
| liver Dice | 147 | 0.856 ± 0.006 | 0.864 [0.845, 0.882] | +0.008 [0.006, 0.010] |
| malignant mass Dice | 87 | 0.448 ± 0.033 | 0.484 [0.414, 0.552] | +0.037 [0.017, 0.057] |
| benign mass Dice | 40 | 0.164 ± 0.047 | 0.151 [0.071, 0.244] | -0.014 [-0.039, 0.010] |
| combined mass Dice | 127 | 0.358 ± 0.031 | 0.379 [0.317, 0.442] | +0.021 [0.005, 0.037] |

FP rate on normal images rests on 20 images (steps of 0.05); the percentile bootstrap collapses at 0/20 or 20/20, so a Wilson interval is also shown. FP components/image use all 147 images.

## Inference speed and memory (MacBook, MPS)

| Model | Mean latency (s) | Median (s) | p95 (s) | Batch wall mean (s) | Images/s | Process-cold first case (s) | Parent high-water RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exp 05 single model (pool 588, fold 4) | 0.988 | 0.525 | 1.576 | 154.1 | 0.954 | 9.3 | 1650 |
| Ensemble, pool 588 (folds 0-4) | 4.816 | 2.591 | 7.641 | 735.4 | 0.200 | 12.4 | 2531 |

Latency = warmed predictor call (all folds, including per-fold weight loading), excluding preprocessing and export; batch wall time = full nnUNetv2_predict process over 147 images, three repeats. Pools 294, 147 and 74 share the network and were not timed.

## Footprint

| Pool | Single model: checkpoint file (MB) | Single model: FP32 weights (MB) | Ensemble: 5 checkpoint files (MB) | Ensemble: FP32 weights (MB) |
|---:|---:|---:|---:|---:|
| 588 | 370.8 | 185.4 | 1854.2 | 927.0 |
| 294 | 370.8 | 185.4 | 1854.2 | 927.0 |
| 147 | 370.8 | 185.4 | 1854.2 | 927.0 |
| 74 | 370.8 | 185.4 | 1854.2 | 927.0 |

Checkpoint files include optimizer and training state; FP32 weights are the network state dict alone. MB = 10⁶ bytes.

## Limitations

- Post hoc ablation, added after the primary analysis was frozen; one test set, one seed.
- Single-fold predictions ran on CUDA (experiment 02); ensembles ran on MPS. Experiment 05 found no decision differences between MPS and CUDA for the pool-588 fold-4 model.
- Each fold model saw 80% of its pool; the ensemble collectively saw 100%.
- No threshold tuning; probabilities are saved for later exploratory analysis only.
