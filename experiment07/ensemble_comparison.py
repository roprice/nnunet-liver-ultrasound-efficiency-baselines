#!/usr/bin/env python3
"""Compare each experiment-07 ensemble with experiment 02's five single-fold models.

Run from the repository root, after all four ensemble runs and the footprint script:
    .venv/bin/python -B experiment07/ensemble_comparison.py

Per-image metrics come from the study's own evaluate_case (unchanged). Single-fold
baselines are read from the frozen predictions dataset, which is never modified.
Writes experiment07/results/{ensemble_predictions.csv, ensemble_comparison.md,
ensemble_comparison.json}. No inference.
"""

import csv
import importlib
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis.predictions_dataset import build_predictions_dataset as bpd  # noqa: E402
from analysis.predictions_dataset.load_predictions_dataset import load_predictions_dataset  # noqa: E402

detection = importlib.import_module("analysis.02_data_efficiency.detection_rates.detection_rates")
segmentation = importlib.import_module("analysis.02_data_efficiency.segmentation_rates.segmentation_rates")
hardware = importlib.import_module("analysis.05_prediction_efficiency.hardware_comparison.hardware_comparison")

CONFIG = json.loads((HERE / "config.json").read_text())
RESULTS = HERE / "results"
PREDICTIONS_ROOT = HERE / "predictions"
RUNS_ROOT = HERE / "runs"
CSV_PATH = RESULTS / "ensemble_predictions.csv"
POOLS = [int(pool) for pool in CONFIG["pools"]]
RESAMPLES = CONFIG["statistics"]["bootstrap_resamples"]
THRESHOLD = CONFIG["statistics"]["improvement_threshold"]
SUCCESS_COUNT = CONFIG["statistics"]["success_count"]
TOLERANCE = 1e-9
CRITERIA = [("presence", "triage_detection_flag", None)] + [
    (name, flag, fp) for name, flag, fp in detection.DETECTION_CRITERIA]
PRESPECIFIED = [("presence-based", "triage_detection_flag"),
                ("overlap IoU > 0", "overlap_detection_iou_00_flag"),
                ("centroid ≤ 1.0 deq", "centroid_detection_deq_100_flag")]
COHORTS = [("malignant", "malignant"), ("benign", "benign"), ("combined", None)]


def ensemble_prediction_dir(pool):
    device = CONFIG["inference"]["device"]
    name = "repeat1" if CONFIG["pools"][str(pool)]["timing"] == "full" else "probabilities"
    return PREDICTIONS_ROOT / f"pool{pool}" / f"predictions_{device}_{name}"


def evaluate_ensembles(pools=POOLS):
    """Evaluate ensemble masks with the study's evaluate_case and write them in its schema."""
    cases = bpd.load_test_cases(REPO / CONFIG["source_archive"])
    rows = []
    for pool in pools:
        directory = ensemble_prediction_dir(pool)
        config = {
            "experiment_name": "ensemble_ablation", "evaluation_split": "test",
            "configuration_id": f"predictions_ensemble_ablation_{pool}images_seed42_folds01234_final",
            "training_set_size": pool, "seed": CONFIG["seed"], "fold": None,
            "epoch": CONFIG["epochs"], "checkpoint": "final",
            "encoder": bpd.read_encoder(directory), "prediction_directory": directory,
        }
        bpd.validate_configuration(config, {f"{case['image_id']}.png" for case in cases})
        rows.extend(bpd.evaluate_case(config, case) for case in cases)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=bpd.FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: "" if row[field] is None else row[field] for field in bpd.FIELDNAMES})
    return load_predictions_dataset(CSV_PATH).rows


def load_baselines():
    """Experiment 02 final-checkpoint rows from the frozen, unmodified predictions dataset."""
    data = load_predictions_dataset()
    manifest = json.loads(detection.MANIFEST_PATH.read_text())
    if data.snapshot_id != manifest["snapshot_id"] or data.snapshot_id != CONFIG["predictions_dataset_snapshot"]:
        raise RuntimeError("Frozen predictions dataset differs from its manifest or the expected snapshot")
    groups = detection.select_groups(data.rows)
    return {pool: groups["final", pool] for pool in POOLS}, data.snapshot_id


def select(rows, field, pathology=None, mass_only=False, normal_only=False):
    selected = [row for row in rows if getattr(row, field) is not None]
    if mass_only:
        selected = detection.cohort_rows(selected, pathology)
    if normal_only:
        selected = [row for row in selected if not row.mass_present]
    return selected


def fold_mean_by_image(rows, field):
    values = {}
    for row in rows:
        values.setdefault(row.image_id, []).append(float(getattr(row, field)))
    if any(len(items) != 5 for items in values.values()):
        raise RuntimeError(f"Expected five single-fold values per image for {field}")
    return {image: statistics.mean(items) for image, items in values.items()}


def compare(ensemble_rows, baseline_rows, field, baseline_cell, **selection):
    """Single-fold mean ± SD | ensemble [CI] | paired difference [CI] for one metric."""
    ensemble = select(ensemble_rows, field, **selection)
    baseline = select(baseline_rows, field, **selection)
    if {row.image_id for row in ensemble} != {row.image_id for row in baseline}:
        raise RuntimeError(f"Ensemble and single-fold images differ for {field}")
    values = {row.image_id: float(getattr(row, field)) for row in ensemble}
    folds = fold_mean_by_image(baseline, field)
    images = sorted(values)
    differences = [values[image] - folds[image] for image in images]
    result = {
        "n_images": len(images),
        "single_fold_mean_sd": baseline_cell(baseline, field),
        "single_fold_mean": statistics.mean(folds[image] for image in images),
        "ensemble": statistics.mean(values[image] for image in images),
        "ensemble_ci95": hardware.mean_interval([values[image] for image in images], RESAMPLES),
        "difference": statistics.mean(differences),
        "difference_ci95": hardware.mean_interval(differences, RESAMPLES),
    }
    return result


def pool_metrics(ensemble_rows, baseline_rows):
    metrics = {}
    for cohort, pathology in COHORTS:
        for name, flag, _ in CRITERIA:
            metrics[f"{cohort} detection, {name}"] = compare(
                ensemble_rows, baseline_rows, flag, detection.detection_cell,
                pathology=pathology, mass_only=True)
    for name, _, fp in CRITERIA[1:]:
        metrics[f"FP components/image, {name}"] = compare(
            ensemble_rows, baseline_rows, fp, detection.fp_per_image_cell)
    metrics["unmatched components/image"] = compare(
        ensemble_rows, baseline_rows, "unmatched_retained_component_count", detection.fp_per_image_cell)
    normal = compare(ensemble_rows, baseline_rows, "triage_detection_flag", detection.detection_cell,
                     normal_only=True)
    flagged = round(normal["ensemble"] * normal["n_images"])
    normal["ensemble_wilson95"] = hardware.wilson(flagged, normal["n_images"])
    metrics["FP rate on normal images"] = normal
    metrics["liver Dice"] = compare(ensemble_rows, baseline_rows, "liver_dice", segmentation.mean_dice_cell)
    for cohort, pathology in COHORTS:
        metrics[f"{cohort} mass Dice"] = compare(
            ensemble_rows, baseline_rows, "mass_dice", segmentation.mean_dice_cell,
            pathology=pathology, mass_only=True)
    return metrics


def improvement(ensemble_detection, ensemble_fp, baseline_detection, baseline_fp,
                threshold=THRESHOLD):
    """Pre-specified rule: net gain >= threshold and detection no lower than experiment 02."""
    net_gain = (ensemble_detection - ensemble_fp) - (baseline_detection - baseline_fp)
    improved = net_gain >= threshold - TOLERANCE and ensemble_detection >= baseline_detection - TOLERANCE
    return net_gain, improved


def prespecified_rule(all_metrics):
    rows = []
    for pool in POOLS:
        metrics = all_metrics[pool]
        fp = metrics["FP rate on normal images"]
        for label, flag in PRESPECIFIED:
            name = next(name for name, field, _ in CRITERIA if field == flag)
            det = metrics[f"malignant detection, {name}"]
            net_gain, improved = improvement(det["ensemble"], fp["ensemble"],
                                             det["single_fold_mean"], fp["single_fold_mean"])
            rows.append({
                "pool": pool, "metric": label,
                "exp02_detection": det["single_fold_mean"], "exp02_fp_normal": fp["single_fold_mean"],
                "exp02_net": det["single_fold_mean"] - fp["single_fold_mean"],
                "ensemble_detection": det["ensemble"], "ensemble_fp_normal": fp["ensemble"],
                "ensemble_net": det["ensemble"] - fp["ensemble"],
                "net_gain": net_gain, "improved": improved,
            })
    count = sum(row["improved"] for row in rows)
    return {"rows": rows, "improved_count": count, "required": SUCCESS_COUNT,
            "success": count >= SUCCESS_COUNT}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def telemetry():
    """Experiment 05 single model versus the pool-588 ensemble (same MacBook, same settings)."""
    timed = [pool for pool in POOLS if CONFIG["pools"][str(pool)]["timing"] == "full"]
    sources = {"Exp 05 single model (pool 588, fold 4)": (
        REPO / CONFIG["exp05_reference"]["mps_inference"], "mps_fold4", "batch_mps_seed42_fold4_repeat")}
    for pool in timed:
        sources[f"Ensemble, pool {pool} (folds 0-4)"] = (
            RUNS_ROOT / f"pool{pool}" / "inference", "mps_folds01234", "batch_mps_repeat")
    result = {}
    for label, (directory, tag, batch_prefix) in sources.items():
        summary = read_csv(directory / f"inference_summary_{tag}.csv")[0]
        batches = [json.loads(path.read_text())["wall_seconds"]
                   for path in sorted(directory.glob(f"{batch_prefix}*.json"))]
        single = json.loads((directory / "single_case_mps.json").read_text())
        result[label] = {
            "mean_latency_seconds": float(summary["mean_seconds"]),
            "median_latency_seconds": float(summary["median_seconds"]),
            "p95_latency_seconds": float(summary["p95_seconds"]),
            "model_load_seconds": float(summary["model_load_seconds"]),
            "parent_high_water_rss_mib": float(summary["parent_process_high_water_rss_mib"]),
            "batch_wall_seconds": batches,
            "batch_wall_mean_seconds": statistics.mean(batches),
            "images_per_second": 147 / statistics.mean(batches),
            "process_cold_first_case_seconds": single["wall_seconds"],
        }
    for pool in timed:
        settings = json.loads((RUNS_ROOT / f"pool{pool}" / "run_settings.json").read_text())
        result[f"Ensemble, pool {pool} (folds 0-4)"]["total_run_wall_seconds"] = settings["wall_seconds"]
        result[f"Ensemble, pool {pool} (folds 0-4)"]["hardware"] = settings["hardware"]
    return result


def fmt(value, digits=3):
    return f"{value:.{digits}f}"


def ci(interval, digits=3):
    return f"[{interval[0]:.{digits}f}, {interval[1]:.{digits}f}]"


def render(report):
    lines = [
        "# Experiment 07: five-fold ensembling ablation of experiment 02",
        "",
        f"Experiment 02 models (seed 42, 150 epochs, final checkpoints) for pools {', '.join(map(str, POOLS))}; "
        "147 held-out AUL images (87 malignant, 40 benign, 20 normal). Ensembles use nnU-Net's default "
        "`-f 0 1 2 3 4` (fold logits averaged, then argmax) on Apple MPS with experiment 05's settings. "
        f"Single-fold baselines: frozen predictions dataset snapshot `{report['snapshot_id']}` (experiment 02, CUDA).",
        "",
        "Single-fold columns are mean ± sample SD across the five fold models (between-model variability, not a "
        f"confidence interval). Ensemble and difference intervals are 95% percentile bootstraps over images "
        f"({RESAMPLES:,} resamples, seed 42), conditional on the trained models. Difference = ensemble − mean of "
        "the five single-fold models, paired by image.",
        "",
        "## Pre-specified success rule",
        "",
        "Malignant-mass detection. Net = detection rate − false-positive rate on normal images. A metric improves "
        f"if the ensemble net is at least {THRESHOLD} above experiment 02's and the ensemble detection rate is no "
        "lower.",
        "",
        "| Pool | Metric | Exp 02 detection | Exp 02 FP/normal | Exp 02 net | Ensemble detection | "
        "Ensemble FP/normal | Ensemble net | Net gain | Improved |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    rule = report["prespecified_rule"]
    for row in rule["rows"]:
        lines.append(
            f"| {row['pool']} | {row['metric']} | {fmt(row['exp02_detection'])} | {fmt(row['exp02_fp_normal'])} | "
            f"{fmt(row['exp02_net'])} | {fmt(row['ensemble_detection'])} | {fmt(row['ensemble_fp_normal'])} | "
            f"{fmt(row['ensemble_net'])} | {row['net_gain']:+.3f} | {'yes' if row['improved'] else 'no'} |")
    lines += ["", f"**{rule['improved_count']} of 12 metrics improved; {rule['required']} required: "
              f"{'success' if rule['success'] else 'not a success'}.**", ""]
    for pool in POOLS:
        lines += [f"## Pool {pool}", "",
                  "| Metric | Images | Single-fold mean ± SD | Ensemble [95% CI] | Difference [95% paired CI] |",
                  "|---|---:|---|---|---|"]
        for name, metric in report["pools"][str(pool)].items():
            ensemble = f"{fmt(metric['ensemble'])} {ci(metric['ensemble_ci95'])}"
            if "ensemble_wilson95" in metric:
                ensemble += f"; Wilson {ci(metric['ensemble_wilson95'])}"
            lines.append(f"| {name} | {metric['n_images']} | {metric['single_fold_mean_sd']} | {ensemble} | "
                         f"{metric['difference']:+.3f} {ci(metric['difference_ci95'])} |")
        lines.append("")
    lines += ["FP rate on normal images rests on 20 images (steps of 0.05); the percentile bootstrap collapses at "
              "0/20 or 20/20, so a Wilson interval is also shown. FP components/image use all 147 images.", "",
              "## Inference speed and memory (MacBook, MPS)", "",
              "| Model | Mean latency (s) | Median (s) | p95 (s) | Batch wall mean (s) | Images/s | "
              "Process-cold first case (s) | Parent high-water RSS (MiB) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, item in report["telemetry"].items():
        lines.append(f"| {label} | {fmt(item['mean_latency_seconds'])} | {fmt(item['median_latency_seconds'])} | "
                     f"{fmt(item['p95_latency_seconds'])} | {fmt(item['batch_wall_mean_seconds'], 1)} | "
                     f"{fmt(item['images_per_second'])} | {fmt(item['process_cold_first_case_seconds'], 1)} | "
                     f"{fmt(item['parent_high_water_rss_mib'], 0)} |")
    lines += ["", "Latency = warmed predictor call (all folds, including per-fold weight loading), excluding "
              "preprocessing and export; batch wall time = full nnUNetv2_predict process over 147 images, three "
              "repeats. Pools 294, 147 and 74 share the network and were not timed.", "",
              "## Footprint", "",
              "| Pool | Single model: checkpoint file (MB) | Single model: FP32 weights (MB) | "
              "Ensemble: 5 checkpoint files (MB) | Ensemble: FP32 weights (MB) |",
              "|---:|---:|---:|---:|---:|"]
    for pool, item in report["footprint"]["pools"].items():
        lines.append(
            f"| {pool} | {item['single_model_full_checkpoint_bytes_mean'] / 1e6:.1f} | "
            f"{item['single_model_fp32_weights_bytes_mean'] / 1e6:.1f} | "
            f"{item['ensemble_full_checkpoint_bytes'] / 1e6:.1f} | {item['ensemble_fp32_weights_bytes'] / 1e6:.1f} |")
    lines += ["", "Checkpoint files include optimizer and training state; FP32 weights are the network state dict "
              "alone. MB = 10⁶ bytes.", "",
              "## Limitations", "",
              "- Post hoc ablation, added after the primary analysis was frozen; one test set, one seed.",
              "- Single-fold predictions ran on CUDA (experiment 02); ensembles ran on MPS. Experiment 05 found no "
              "decision differences between MPS and CUDA for the pool-588 fold-4 model.",
              "- Each fold model saw 80% of its pool; the ensemble collectively saw 100%.",
              "- No threshold tuning; probabilities are saved for later exploratory analysis only.", ""]
    return "\n".join(lines)


def main():
    ensemble_rows = evaluate_ensembles()
    baselines, snapshot_id = load_baselines()
    pools = {}
    for pool in POOLS:
        rows = [row for row in ensemble_rows if row.training_set_size == pool]
        pools[pool] = pool_metrics(rows, baselines[pool])
    report = {
        "snapshot_id": snapshot_id,
        "bootstrap": {"resamples": RESAMPLES, "seed": 42, "method": "percentile, images"},
        "prespecified_rule": prespecified_rule(pools),
        "pools": {str(pool): metrics for pool, metrics in pools.items()},
        "telemetry": telemetry(),
        "footprint": json.loads((RESULTS / "footprint.json").read_text()),
    }
    (RESULTS / "ensemble_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    (RESULTS / "ensemble_comparison.md").write_text(render(report))
    print(f"Wrote {RESULTS / 'ensemble_comparison.md'}")


if __name__ == "__main__":
    main()
