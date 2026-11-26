"""Sweep the relative noise floor against the detection criteria.

Run from the repository root (as a module):
    python3 -m analysis.01_training_efficiency.noise_floor_analysis.noise_floor_analysis

Output:
    analysis/01_training_efficiency/noise_floor_analysis/noise_floor_analysis.md
    analysis/01_training_efficiency/noise_floor_analysis/noise_floor_analysis.json
"""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from skimage.measure import label

from analysis.predictions_dataset.constants import MIN_PRED_AREA_FRACTION
from analysis.predictions_dataset import build_predictions_dataset as builder
from analysis.predictions_dataset.load_predictions_dataset import (
    load_predictions_dataset,
)
from experiments.prepare_data.aul_splits import folds_for_scale

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
MANIFEST_PATH = (
    SCRIPT_DIR.parent.parent / "predictions_dataset"
    / "predictions_dataset_manifest.json"
)
VALIDATION_ARCHIVE = PROJECT_ROOT / "archives/02_data_efficiency"
VALIDATION_DATASET = "Dataset001_AUL"
VALIDATION_TRAINER = "nnUNetTrainer_dataSubsets_Seed42"
REPORT = importlib.import_module("analysis.02_data_efficiency.detection_rates.detection_rates")
COMPARISON_FRACTIONS = [0.0003, 0.0002]

EXPERIMENT_NAME = "training_efficiency"
EVALUATION_SPLIT = "test"
MASS_VALUE = 2
CONNECTIVITY = 2

FRACTIONS = [
    0.00005,
    0.0001,
    0.0002,
    MIN_PRED_AREA_FRACTION,
    0.0004,
    0.0005,
]

CRITERIA = [
    "triage",
    "centroid_025",
    "centroid_050",
    "centroid_100",
    "overlap_000",
    "overlap_020",
    "overlap_050",
]
CRITERION_LABELS = {
    "triage": "Triage",
    "centroid_025": "Centroid 0.25",
    "centroid_050": "Centroid 0.5",
    "centroid_100": "Centroid 1.0",
    "overlap_000": "Overlap >0",
    "overlap_020": "Overlap >0.2",
    "overlap_050": "Overlap >0.5",
}
BASELINE_FIELDS = {
    "triage": "triage_detection_flag",
    "centroid_025": "centroid_detection_deq_025_flag",
    "centroid_050": "centroid_detection_deq_050_flag",
    "centroid_100": "centroid_detection_deq_100_flag",
    "overlap_000": "overlap_detection_iou_00_flag",
    "overlap_020": "overlap_detection_iou_02_flag",
    "overlap_050": "overlap_detection_iou_05_flag",
}


def retained_mass_mask(raw_mass_mask, fraction):
    """Retain components >= ``fraction`` of the image area."""
    min_area = int(fraction * raw_mass_mask.size)
    components = label(raw_mass_mask, connectivity=CONNECTIVITY)
    retained = np.zeros_like(raw_mass_mask, dtype=bool)
    for component in range(1, components.max() + 1):
        component_mask = components == component
        if int(component_mask.sum()) >= min_area:
            retained[component_mask] = True
    return retained


def detection_results(reference, retained_prediction):
    """Evaluate all seven detection criteria from one retained labeling."""
    labeled_prediction = label(retained_prediction, connectivity=CONNECTIVITY)
    if labeled_prediction.max() == 0:
        return {criterion: False for criterion in CRITERIA}

    predicted_centroids = []
    max_iou = 0.0
    for component in range(1, labeled_prediction.max() + 1):
        component_mask = labeled_prediction == component
        predicted_centroids.append(np.argwhere(component_mask).mean(axis=0))
        intersection = int(np.logical_and(component_mask, reference).sum())
        union = int(np.logical_or(component_mask, reference).sum())
        if union:
            max_iou = max(max_iou, intersection / union)

    labeled_reference = label(reference, connectivity=CONNECTIVITY)
    closest_centroid_ratio = float("inf")
    predicted_centroids = np.asarray(predicted_centroids)
    for component in range(1, labeled_reference.max() + 1):
        coordinates = np.argwhere(labeled_reference == component)
        gt_centroid = coordinates.mean(axis=0)
        equivalent_diameter = 2 * np.sqrt(len(coordinates) / np.pi)
        closest_distance = np.linalg.norm(
            predicted_centroids - gt_centroid, axis=1
        ).min()
        closest_centroid_ratio = min(
            closest_centroid_ratio, closest_distance / equivalent_diameter
        )

    return {
        "triage": True,
        "centroid_025": closest_centroid_ratio <= 0.25,
        "centroid_050": closest_centroid_ratio <= 0.5,
        "centroid_100": closest_centroid_ratio <= 1.0,
        "overlap_000": max_iou > 0.0,
        "overlap_020": max_iou > 0.2,
        "overlap_050": max_iou > 0.5,
    }


def load_mass_masks(row):
    """Return (prediction_mass_bool, reference_mass_bool) for one row."""
    pred = np.asarray(Image.open(PROJECT_ROOT / row.prediction_path))
    ref = np.asarray(Image.open(PROJECT_ROOT / row.reference_path))
    return pred == MASS_VALUE, ref == MASS_VALUE


def load_validation_cases(archive=VALIDATION_ARCHIVE):
    """Locate each development image's held-out final-150 prediction."""
    raw = archive / "nnUNet_raw" / VALIDATION_DATASET
    mapping = json.loads((raw / "case_mapping.json").read_text())
    splits_path = archive / "nnUNet_preprocessed" / VALIDATION_DATASET / "splits_final.json"
    splits = json.loads(splits_path.read_text())
    if splits != folds_for_scale(mapping, 588):
        raise ValueError("Validation splits do not match the full-pool fold assignments")
    entries = {entry["case_name"]: entry for entry in mapping}
    model = archive / "nnUNet_results" / VALIDATION_DATASET / (
        f"{VALIDATION_TRAINER}__nnUNetPlans__2d"
    )
    cases = []
    for fold, split in enumerate(splits):
        fold_dir = model / f"fold_{fold}"
        metadata = json.loads((fold_dir / "checkpoint_metadata.json").read_text())
        checkpoint = metadata["checkpoints"]["checkpoint_final.pth"]
        if (checkpoint["current_epoch"] != 150 or checkpoint["fold"] != fold
                or checkpoint["trainer_name"] != VALIDATION_TRAINER):
            raise ValueError(f"Unexpected validation checkpoint in {fold_dir}")
        predictions = fold_dir / "validation"
        if {path.stem for path in predictions.glob("*.png")} != set(split["val"]):
            raise ValueError(f"Validation masks do not match held-out cases in {predictions}")
        for image_id in split["val"]:
            reference = raw / "labelsTr" / f"{image_id}.png"
            if not reference.is_file():
                raise FileNotFoundError(reference)
            cases.append({
                "image_id": image_id,
                "fold": fold,
                "mass_present": entries[image_id]["category"] != "Normal",
                "prediction_path": predictions / f"{image_id}.png",
                "reference_path": reference,
            })
    return cases


def sweep_validation(cases):
    """Compare candidate floors to unfiltered out-of-fold predictions."""
    results = [
        {
            "fraction": fraction,
            **{f"{criterion}_lost": 0 for criterion in CRITERIA},
            "normal_fp_images": 0,
            "normal_fp_components": 0,
        }
        for fraction in [0.0, *FRACTIONS]
    ]
    baseline_detected = {criterion: 0 for criterion in CRITERIA}
    selected_floor_normals = []
    total_area = 0
    for case in cases:
        with Image.open(case["prediction_path"]) as image:
            prediction = np.asarray(image) == MASS_VALUE
        with Image.open(case["reference_path"]) as image:
            reference = np.asarray(image) == MASS_VALUE
        if prediction.ndim != 2 or prediction.shape != reference.shape:
            raise ValueError(f"Invalid validation mask dimensions for {case['image_id']}")
        if bool(reference.any()) != case["mass_present"]:
            raise ValueError(f"Reference mass presence disagrees with mapping for {case['image_id']}")
        total_area += prediction.size
        baseline = detection_results(reference, prediction)
        if case["mass_present"]:
            for criterion in CRITERIA:
                baseline_detected[criterion] += int(baseline[criterion])
        for result in results:
            retained = retained_mass_mask(prediction, result["fraction"])
            if case["mass_present"]:
                detections = detection_results(reference, retained)
                for criterion in CRITERIA:
                    result[f"{criterion}_lost"] += int(
                        baseline[criterion] and not detections[criterion]
                    )
            else:
                components = int(label(retained, connectivity=CONNECTIVITY).max())
                result["normal_fp_images"] += int(components > 0)
                result["normal_fp_components"] += components
                if result["fraction"] == MIN_PRED_AREA_FRACTION:
                    selected_floor_normals.append({
                        "image_id": case["image_id"], "fold": case["fold"],
                        "flagged": components > 0,
                    })
    mean_area = round(total_area / len(cases))
    for result in results:
        result["aul_average_px"] = int(result["fraction"] * mean_area)
    return {
        "source_archive": str(VALIDATION_ARCHIVE.relative_to(PROJECT_ROOT)),
        "dataset": VALIDATION_DATASET,
        "trainer": VALIDATION_TRAINER,
        "checkpoint": "checkpoint_final.pth",
        "epochs": 150,
        "image_count": len(cases),
        "mass_present_count": sum(case["mass_present"] for case in cases),
        "normal_count": sum(not case["mass_present"] for case in cases),
        "aul_mean_area_px": mean_area,
        "baseline_floor_fraction": 0.0,
        "baseline_detected": baseline_detected,
        "results": results,
        "selected_floor_normals": selected_floor_normals,
    }


def pooled_normal_fp(data_rows, validation):
    """Pool each fold's 20 test-normal FPs with the out-of-fold normals it predicted."""
    test_normals = [row for row in data_rows
                    if row.experiment_name == "data_efficiency"
                    and row.evaluation_split == "test"
                    and row.training_set_size == 588 and row.checkpoint == "final"
                    and not row.mass_present]
    oof_normals = validation["selected_floor_normals"]
    test_ids = {row.image_id for row in test_normals}
    oof_ids = [normal["image_id"] for normal in oof_normals]
    if len(set(oof_ids)) != len(oof_ids):
        raise ValueError("An out-of-fold normal is predicted by more than one fold")
    if test_ids & set(oof_ids):
        raise ValueError("Test and out-of-fold normals overlap")
    folds = []
    for fold in REPORT.FOLDS:
        test = [row for row in test_normals if row.fold == fold]
        oof = [normal for normal in oof_normals if normal["fold"] == fold]
        if {row.image_id for row in test} != test_ids:
            raise ValueError(f"Fold {fold} does not predict every test normal")
        test_fp = sum(bool(row.triage_detection_flag) for row in test)
        oof_fp = sum(normal["flagged"] for normal in oof)
        folds.append({
            "fold": fold, "test_normal_count": len(test), "test_fp_images": test_fp,
            "oof_normal_count": len(oof), "oof_fp_images": oof_fp,
            "pooled_rate": (test_fp + oof_fp) / (len(test) + len(oof)),
        })
    return {
        "floor_fraction": MIN_PRED_AREA_FRACTION,
        "test_normal_count": len(test_ids),
        "oof_normal_count": len(oof_ids),
        "aggregation": "Per fold (test FPs + that fold's OOF FPs) / (test normals + that "
                       "fold's OOF normals); mean ± sample SD across five folds",
        "test_rate": REPORT.format_rate([fold["test_fp_images"] / fold["test_normal_count"]
                                         for fold in folds]),
        "pooled_rate": REPORT.format_rate([fold["pooled_rate"] for fold in folds]),
        "folds": folds,
    }


def compare_test_floors(data_rows):
    rows = [row for row in data_rows
            if row.experiment_name == "data_efficiency"
            and row.evaluation_split == "test"
            and row.training_set_size == 588 and row.checkpoint == "final"]
    cases = {case["image_id"]: case for case in builder.load_test_cases(VALIDATION_ARCHIVE)}
    if {row.fold for row in rows} != set(REPORT.FOLDS):
        raise ValueError("Comparison requires folds 0-4")
    for fold in REPORT.FOLDS:
        group = [row for row in rows if row.fold == fold]
        if (len(group) != 147 or {row.image_id for row in group} != set(cases)
                or len(REPORT.cohort_rows(group, "malignant")) != 87
                or len(REPORT.cohort_rows(group, "benign")) != 40
                or sum(not row.mass_present for row in group) != 20
                or {row.epoch for row in group} != {150}
                or len({row.configuration_id for row in group}) != 1):
            raise ValueError(f"Unexpected comparison cohort or checkpoint in fold {fold}")
    criteria = [("Presence", "triage_detection_flag", None)]
    labels = {field: CRITERION_LABELS[key] for key, field in BASELINE_FIELDS.items()}
    criteria.extend((labels[flag], flag, fp) for _, flag, fp in REPORT.DETECTION_CRITERIA)
    fields = [field for _, flag, fp in criteria for field in (flag, fp) if field]
    results = []
    original_floor = builder.MIN_PRED_AREA_FRACTION
    try:
        for fraction in dict.fromkeys([MIN_PRED_AREA_FRACTION, *COMPARISON_FRACTIONS]):
            builder.MIN_PRED_AREA_FRACTION = fraction
            evaluated = []
            for old in rows:
                config = {field: getattr(old, field) for field in (
                    "experiment_name", "evaluation_split", "configuration_id",
                    "training_set_size", "seed", "fold", "epoch", "checkpoint", "encoder",
                )}
                config["prediction_directory"] = (PROJECT_ROOT / old.prediction_path).parent
                new = builder.evaluate_case(config, cases[old.image_id])
                if fraction == MIN_PRED_AREA_FRACTION:
                    for field in fields:
                        if new[field] != getattr(old, field):
                            raise AssertionError(
                                f"Comparison baseline mismatch: {old.configuration_id}, "
                                f"{old.image_id}, {field}"
                            )
                evaluated.append(SimpleNamespace(**new))
            if fraction not in COMPARISON_FRACTIONS:
                continue
            malignant = REPORT.cohort_rows(evaluated, "malignant")
            normal = [row for row in evaluated if not row.mass_present]
            fp_normal = REPORT.detection_cell(normal, "triage_detection_flag")
            results.append({
                "fraction": fraction,
                "criteria": [{
                    "criterion": name,
                    "detection_rate": REPORT.detection_cell(malignant, flag),
                    "fp_per_image": REPORT.fp_per_image_cell(evaluated, fp) if fp else None,
                    "fp_per_normal_image": fp_normal,
                } for name, flag, fp in criteria],
            })
    finally:
        builder.MIN_PRED_AREA_FRACTION = original_floor
    return {
        "experiment_name": "data_efficiency", "evaluation_split": "test",
        "training_set_size": 588, "checkpoint": "final", "epochs": 150,
        "fold_count": 5, "row_count": len(rows),
        "images_per_fold": 147, "malignant_per_fold": 87,
        "benign_per_fold": 40, "normal_per_fold": 20,
        "baseline_verified_fraction": MIN_PRED_AREA_FRACTION,
        "aggregation": "Mean ± sample SD across five folds",
        "denominators": {
            "detection_rate": "87 malignant images per fold",
            "fp_per_image": "147 test images per fold (malignant, benign and normal)",
            "fp_per_normal_image": "20 normal images per fold; fraction with any retained mass prediction",
        },
        "interpretation": "Test-informed comparison, not independent validation of floor selection.",
        "results": sorted(results, key=lambda result: COMPARISON_FRACTIONS.index(result["fraction"])),
    }


def main():
    data = load_predictions_dataset()
    with open(MANIFEST_PATH) as file:
        manifest = json.load(file)
    if manifest["snapshot_id"] != data.snapshot_id:
        raise RuntimeError(
            "predictions_dataset.csv does not match its build manifest; "
            "rebuild the dataset first"
        )

    experiment_rows = [
        row for row in data.rows
        if row.experiment_name == EXPERIMENT_NAME
        and row.evaluation_split == EVALUATION_SPLIT
    ]
    image_areas = {
        row.image_id: row.image_height_px * row.image_width_px
        for row in experiment_rows
    }
    mean_area = round(sum(image_areas.values()) / len(image_areas))

    rows = [row for row in experiment_rows if row.mass_present]
    print(f"{len(rows)} mass-present rows")

    baseline = {
        criterion: {
            (row.configuration_id, row.image_id):
                getattr(row, BASELINE_FIELDS[criterion])
            for row in rows
        }
        for criterion in CRITERIA
    }

    masks = {
        (row.configuration_id, row.image_id): load_mass_masks(row)
        for row in rows
    }

    results = []
    for fraction in FRACTIONS:
        lost = {criterion: 0 for criterion in CRITERIA}
        for row in rows:
            key = (row.configuration_id, row.image_id)
            pred_mass, ref_mass = masks[key]
            retained = retained_mass_mask(pred_mass, fraction)
            detections = detection_results(ref_mass, retained)
            for criterion in CRITERIA:
                if baseline[criterion][key] and not detections[criterion]:
                    lost[criterion] += 1
            if fraction == MIN_PRED_AREA_FRACTION:
                for criterion in CRITERIA:
                    if baseline[criterion][key] != detections[criterion]:
                        raise AssertionError(
                            "Sweep does not reproduce the predictions-dataset "
                            f"baseline at fraction {MIN_PRED_AREA_FRACTION} "
                            f"for {key} ({criterion})"
                        )
        results.append({
            "fraction": fraction,
            "aul_average_px": int(fraction * mean_area),
            **{f"{criterion}_lost": lost[criterion] for criterion in CRITERIA},
        })
        print(
            f"fraction {fraction:.5f}: "
            + ", ".join(f"{criterion}={lost[criterion]}" for criterion in CRITERIA)
        )

    comparison = compare_test_floors(data.rows)
    validation = sweep_validation(load_validation_cases())
    pooled = pooled_normal_fp(data.rows, validation)
    write_markdown(results, mean_area, data.snapshot_id, manifest["schema_version"], validation, comparison, pooled)
    write_json(results, mean_area, data.snapshot_id, manifest["schema_version"], validation, comparison, pooled)


def write_markdown(results, mean_area, snapshot_id, schema_version, validation, comparison, pooled):
    """Write the sweep table with the notes below it."""
    lines = [
        "# Relative noise-floor sweep",
        "",
        "## Full-data malignant test comparison (Experiment 02, final 150 epochs)",
        "",
        "Training-set size 588; the same 147 test images are evaluated by each of five fold models "
        "(735 rows). Values are mean ± sample SD across five folds. Detection uses 87 malignant "
        "images per fold; localization FP/image counts uncredited components across all 147 "
        "test images (87 malignant, 40 benign, 20 normal). FP/normal image is the fraction of "
        "20 normal images with any retained mass prediction, shared by all criteria. "
        "Presence FP/image is N/A.",
        "",
        "This comparison is test-informed, not independent validation of floor selection. "
        "The following sweeps provide context for the candidate floors.",
        "",
        "| Criterion | " + " | ".join(
            f"{metric} ({result['fraction']:.4f})"
            for result in comparison["results"]
            for metric in ("Detection rate", "FP/image", "FP/normal image")
        ) + " |",
        "|---|---|---|---|---|---|---|",
    ]
    for index, criterion in enumerate(comparison["results"][0]["criteria"]):
        cells = [criterion["criterion"]]
        for result in comparison["results"]:
            cells.extend(result["criteria"][index][field] or "N/A" for field in (
                "detection_rate", "fp_per_image", "fp_per_normal_image",
            ))
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "## Out-of-fold validation sweep (150 epochs, full development pool)",
        "",
        f"Experiment 02 final-checkpoint predictions for {validation['image_count']} "
        f"development images ({validation['mass_present_count']} mass-present, "
        f"{validation['normal_count']} normal), each evaluated only by its held-out fold model.",
        "",
        "| Fraction | AUL average (px) | Triage lost | Centroid 0.25 lost | Centroid 0.5 lost "
        "| Centroid 1.0 lost | Overlap >0 lost | Overlap >0.2 lost | Overlap >0.5 lost "
        "| Normal FP images | Normal FP components |",
        "|------:|------:|------:|------:|------:|------:|------:|------:|------:|------:|------:|",
    ])
    for result in validation["results"]:
        values = [result[f"{criterion}_lost"] for criterion in CRITERIA]
        values.extend([result["normal_fp_images"], result["normal_fp_components"]])
        lines.append(
            f"| {result['fraction']:.5f} | {result['aul_average_px']} | "
            + " | ".join(str(value) for value in values) + " |"
        )
    lines.extend([
        "",
        "Lost counts are unique mass-present images detected without filtering but missed "
        "at the candidate floor, per criterion. Normal FP images counts normal images with "
        "any retained mass prediction; normal FP components counts all retained mass "
        "components on those images. Lower FP counts indicate greater false-positive removal.",
        "",
        "Unfiltered detections: " + ", ".join(
            f"{CRITERION_LABELS[criterion]} {validation['baseline_detected'][criterion]}"
            f"/{validation['mass_present_count']}"
            for criterion in CRITERIA
        ) + ".",
        "",
        "The AUL-average column uses the mean development-image area of "
        f"{validation['aul_mean_area_px']:,} px. Filtering uses each image's actual area, "
        "with the pixel threshold rounded down and 8-connected components at or above "
        "that threshold retained. This sweep does not change the selected floor.",
        "",
        f"## Pooled normal FP rate ({pooled['floor_fraction']} floor, "
        f"n={pooled['test_normal_count'] + pooled['oof_normal_count']})",
        "",
        f"Pools the {pooled['test_normal_count']} held-out test normals with the "
        f"{pooled['oof_normal_count']} out-of-fold validation normals. Each OOF normal was "
        "predicted by the single fold that excluded it from training; every fold predicts all "
        "test normals. Per fold, the rate is (test FPs + that fold's OOF FPs) / (test normals + "
        "that fold's OOF normals). A normal image is flagged if it has any retained mass "
        "prediction, so the rate is shared by all criteria.",
        "",
        "| Fold | Test FP images | OOF FP images | Pooled FP rate |",
        "|------:|------:|------:|------:|",
        *(f"| {fold['fold']} | {fold['test_fp_images']}/{fold['test_normal_count']} | "
          f"{fold['oof_fp_images']}/{fold['oof_normal_count']} | {fold['pooled_rate']:.3f} |"
          for fold in pooled["folds"]),
        "",
        f"Test-only FP rate: {pooled['test_rate']}. Pooled FP rate: {pooled['pooled_rate']} "
        "(mean ± sample SD across five folds).",
        "",
        "## Existing internal test sweep",
        "",
        f"Dataset snapshot `{snapshot_id}` (schema version {schema_version}).",
        "",
        "| Fraction | AUL average (px) | Triage | Centroid 0.25 | Centroid 0.5 "
        "| Centroid 1.0 | Overlap >0 | Overlap >0.2 | Overlap >0.5 |",
        "|------:|------:|------:|------:|------:|------:|------:|------:|------:|",
    ])
    for result in results:
        values = [result[f"{criterion}_lost"] for criterion in CRITERIA]
        lines.append(
            f"| {result['fraction']:.5f} | {result['aul_average_px']} | "
            + " | ".join(str(value) for value in values)
            + " |"
        )
    lines.extend([
        "",
        "Each row is a candidate noise floor as a fraction of image area. "
        "Values are counts of mass-present test cases detected under the "
        f"selected floor ({MIN_PRED_AREA_FRACTION}) that are missed under the "
        "candidate, per detection criterion.",
        "",
        "The AUL-average column converts each fraction to pixels using the "
        f"mean test-image area of {mean_area:,} px.",
        "",
    ])
    out = SCRIPT_DIR / "noise_floor_analysis.md"
    out.write_text("\n".join(lines))
    print(f"Wrote {out}")


def write_json(results, mean_area, snapshot_id, schema_version, validation, comparison, pooled):
    """Write the machine-readable sweep results."""
    payload = {
        "dataset_snapshot": snapshot_id,
        "schema_version": schema_version,
        "description": (
            "Sweep of a relative noise floor (fraction of image area) against "
            "the selected floor. 'lost' counts mass-present cases detected "
            "under the selected floor but missed under the candidate."
        ),
        "aul_mean_area_px": mean_area,
        "baseline_floor_fraction": MIN_PRED_AREA_FRACTION,
        "criteria": CRITERIA,
        "results": results,
        "validation": validation,
        "test_comparison": comparison,
        "pooled_normal_fp": pooled,
    }
    out = SCRIPT_DIR / "noise_floor_analysis.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
