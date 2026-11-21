The predictions dataset centralizes all predictions from the study's experiments.

It includes the 51 fields described in the table below.


| Field name | Sample value | Purpose |
|---|---|---|
| `experiment_name` | `training_efficiency` | What experiment the prediction is from |
| `evaluation_split` | `external_clean` | Whether prediction is from internal or external testing |
| `configuration_id` | `predictions_training_efficiency_588images_seed42_fold0_best` | Reveals prediction run . |
| `training_set_size` | 588 | Size of training image pool for prediction model |
| `seed` | 42 | What seed is associated with run (it's always 42) |
| `fold` | 0 | What fold pertains to prediction run. |
| `epoch` | 149 | Used to record a best checkpoint. |
| `checkpoint` | best | What saved checkpoint is associated with this prediction (used in experiment 01). |
| `encoder` | PlainConvUNet | Identifies the network encoder architecture for this prediction (always PlainConvUNet). |
| `prediction_path` | `archives/.../liver_0589.png` | Location of saved prediction mask |
| `reference_path` | `archives/.../labelsTs/liver_0589.png` | Location of annotation mask file |
| `image_id` | `liver_0589`, `smc_Hem_10_d47641ff` | Provides a cross-experiment identifer for each test image |
| `pathology` | benign | Whether test image is benign, malignant, or normal pathology (used in both external and external predictions) |
| `original_data_path` | `archives/.../Benign/image/41.jpg` | Locatation of original source image |
| `evaluation_unit` | image | What the observed unit is; it's always image, as opposed to mass, patient, volume, etc. |
| `mass_present` | True | Indicates whether source label indicate image has a mass |
| `image_height_px` | 576 | Evaluated image height |
| `image_width_px` | 720 | Evaluated image width |
| `ground_truth_mass_area_px` | 47,499 | Mass area of annotated mass mask |
| `predicted_mass_area_raw_px` | 46,822 | Aggregate of predicted mass area(s) before filtering out masses with noise floor filter |
| `predicted_mass_area_retained_px` | 46,288 | Mass area remaining after noise floor filtering |
| `raw_intersection_area_px` | 44,979 | Shared (overlapping) pixels between unfiltered prediction and annotated mass masks |
| `raw_union_area_px` | 753 | Total area covered by the ground-truth mass and/or the model's predictions, before filtering for noise floor |
| `retained_intersection_area_px` | 340 | Shared (overlapping) pixels between filtered prediction and annotated mass masks |
| `retained_union_area_px` | 693 | Total area covered by the ground-truth mass and/or the model's predictions, after filtering for noise floor. |
| `mass_dice` | 0.7673 | Standard Dice coefficient for masses (combining malignant and benign) |
| `liver_dice` | 0.9434 | Standard Dice coefficient |
| `mass_iou` | 0.4774 | After noise floor filter, measures IoU among (all) predicted components and annotated mass masks |
| `max_retained_component_iou` | 0.4866 | After noise floor filter, removes all components but the one with the highest IoU, then records its IoU against the entire annotated mass |
| `retained_component_count` | 1 | A count of how many prediction components remain after noise floor filter |
| `unmatched_retained_component_count` | 0 | A count of how many components do not overlap with annotated mass mask |
| `overlap_detection_iou_00_fp_count` | 0 | A count of how many components remain after noise floor filter but do not overlap |
| `overlap_detection_iou_02_fp_count` | 0 | A count of how many components remain after noise floor filter but do not overlap at more than IoU>0.2 |
| `overlap_detection_iou_05_fp_count` | 1 | A count of how many components remain after noise floor filter but do not overlap at more than IoU>0.5. |
| `centroid_detection_deq_025_fp_count` | 0 | A count of how many components remain after noise floor filter but whose centroids are not within 0.25 of equivalent diameter |
| `centroid_detection_deq_050_fp_count` | 0 | A count of how many components remain after noise floor filter but whose centroids are not within 0.5 of diameter |
| `centroid_detection_deq_100_fp_count` | 0 | A count of how many components remain after noise floor filter but whose centroids are not within 1.0 of equivalent diameter |
| `triage_detection_flag` | True | After noise-floor filtering is there a predicted mass remaining to count against presence-based detection. |
| `overlap_detection_iou_00_flag` | True | Indicates whether any retained component achieves strictly positive mass IoU. |
| `overlap_detection_iou_02_flag` | True | Indicates whether any retained component achieves mass IoU exceeding 0.2. |
| `overlap_detection_iou_05_flag` | False | Indicates whether any retained component achieves mass IoU exceeding 0.5. |
| `centroid_detection_deq_025_flag` | True | Indicates whether any retained centroid lies within 0.25 equivalent diameters. |
| `centroid_detection_deq_050_flag` | True | Indicates whether any retained centroid lies within 0.50 equivalent diameters. |
| `centroid_detection_deq_100_flag` | True | Indicates whether any retained centroid lies within 1.00 equivalent diameters. |
| `normal_false_positive` | *empty* | Flags retained mass predictions on images annotated as normal only |
| `outcome_category` | `overlapping_detected` | Categorizes image outcomes using detected status and detection type |
| `proxy_mass_available` | True | Whether a separate proxy mass reference exists |
| `proxy_mass_reference_path` | `archives/.../automatic/smc_Hem_10_d47641ff.png` | Location of proxy mass mask |
| `proxy_mass_method` | `twin_diff` | Identifies the extraction method used to construct the proxy mask |
| `proxy_mass_area_px` | 7,224 | Counts mass pixels in the separately stored proxy reference mask |
| `mean_pairwise_positive_fold_retained_mask_iou` | 0.7370 | Records the mean pairwise retained mask IoU among positive prediction folds |
