#!/usr/bin/env python3
"""Run experiment 07: five-fold ensemble of one experiment-02 pool on the MacBook (MPS).

Run from the repository root, e.g.:
    .venv/bin/python -B experiment07/ensemble_runner.py --pool 588 --check-only
    caffeinate -i .venv/bin/python -B experiment07/ensemble_runner.py --parity-check
    caffeinate -i .venv/bin/python -B experiment07/ensemble_runner.py --pool 588

Pool 588 uses experiment 05's full timing protocol; pools 294, 147 and 74 get one
prediction pass. Every pass verifies the five checkpoints against archived
metadata. Reports go to experiment07/runs/<run>/, masks and probabilities to
experiment07/predictions/<run>/. Both must be new or empty. No Git is used.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib
from importlib.metadata import distributions, version
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
b05 = importlib.import_module("experiments.05_prediction_efficiency.benchmark_inference")
r05 = importlib.import_module("experiments.05_prediction_efficiency.prediction_efficiency_runner")

CONFIG = json.loads((HERE / "config.json").read_text())
PLAN = HERE / "analysis_plan.md"
PLAN_LOCK = HERE / "analysis_plan.lock"
RUNS_ROOT = HERE / "runs"
PREDICTIONS_ROOT = HERE / "predictions"
BENCHMARK = HERE / "ensemble_benchmark.py"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pool_settings(pool):
    require(str(pool) in CONFIG["pools"], f"Unknown pool: {pool}")
    return CONFIG["pools"][str(pool)]


def check_test_set(raw, case_limit=None):
    dataset = raw / CONFIG["test_dataset"]
    mapping = json.loads((dataset / "case_mapping.json").read_text())
    testing = {entry["case_name"]: entry["category"].lower()
               for entry in mapping if entry["split"] == "test"}
    require(len(testing) == 147 and Counter(testing.values()) == {"malignant": 87, "benign": 40, "normal": 20},
            "Expected 147 held-out cases: 87 malignant, 40 benign, 20 normal")
    _, case_lists, sizes = b05.discover_cases(raw, case_limit)
    require({path.name for path in (dataset / "imagesTs").glob("*.png")}
            == {f"{case}_0000.png" for case in testing}, "Test images differ from case_mapping.json")
    return {case: testing[case] for case in sizes}, case_lists, sizes


def check_checkpoints(results, pool, folds):
    settings = pool_settings(pool)
    model = results / settings["dataset_name"] / f"{CONFIG['trainer']}__nnUNetPlans__2d"
    dataset = json.loads((model / "dataset.json").read_text())
    plans = json.loads((model / "plans.json").read_text())
    require(dataset["numTraining"] == pool and plans["dataset_name"] == settings["dataset_name"],
            f"Model folder does not match pool {pool}: {model}")
    evidence = {}
    for fold in folds:
        checkpoint = model / f"fold_{fold}" / CONFIG["checkpoint"]
        saved = json.loads((checkpoint.parent / "checkpoint_metadata.json").read_text())["checkpoints"][CONFIG["checkpoint"]]
        require(saved["fold"] == fold and saved["current_epoch"] == CONFIG["epochs"]
                and saved["trainer_name"] == CONFIG["trainer"],
                f"Checkpoint metadata mismatch: {checkpoint}")
        require(checkpoint.stat().st_size == saved["size_bytes"] and r05.file_sha256(checkpoint) == saved["sha256"],
                f"Checkpoint differs from archived checksum/size: {checkpoint}")
        evidence[str(fold)] = {"path": str(checkpoint), "bytes": saved["size_bytes"], "sha256": saved["sha256"]}
    return evidence


def check_plan_lock(lock=True):
    """Record the analysis plan's hash on the first real run; refuse if it changes later."""
    require(PLAN.is_file(), f"Missing analysis plan: {PLAN}")
    digest = r05.file_sha256(PLAN)
    if PLAN_LOCK.exists():
        require(PLAN_LOCK.read_text().strip() == digest,
                "analysis_plan.md changed after it was locked; record an amendment instead of editing it")
    elif lock:
        PLAN_LOCK.write_text(digest + "\n")
    return digest


def mask_arrays(directory, sizes):
    import numpy as np
    from PIL import Image
    b05.validate_masks(directory, sizes)
    arrays = {}
    for case in sizes:
        with Image.open(directory / f"{case}.png") as image:
            arrays[case] = np.asarray(image)
    return arrays


def compare_masks(left, right, sizes):
    """Return case IDs whose masks differ by any pixel."""
    import numpy as np
    a, b = mask_arrays(left, sizes), mask_arrays(right, sizes)
    return [case for case in sizes if not np.array_equal(a[case], b[case])]


def check_probabilities(directory, sizes):
    """Every saved probability map sums to 1 and its argmax equals the saved mask."""
    import numpy as np
    masks = mask_arrays(directory, sizes)
    problems = []
    for case in sizes:
        probabilities = np.load(directory / f"{case}.npz")["probabilities"]
        if probabilities.ndim == 4 and probabilities.shape[1] == 1:
            probabilities = probabilities[:, 0]  # nnU-Net stores 2D maps as (classes, 1, height, width)
        if probabilities.shape[0] != 3 or probabilities.shape[1:] != masks[case].shape:
            problems.append(f"{case}: shape {probabilities.shape}")
        elif not np.allclose(probabilities.sum(axis=0), 1, atol=1e-4):
            problems.append(f"{case}: probabilities do not sum to 1")
        elif not np.array_equal(probabilities.argmax(axis=0), masks[case]):
            problems.append(f"{case}: argmax differs from saved mask")
    return problems


def directory_bytes(directory, suffix):
    return sum(path.stat().st_size for path in directory.glob(f"*{suffix}"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", type=int, choices=(588, 294, 147, 74))
    parser.add_argument("--parity-check", action="store_true",
                        help="Pool 588, fold 4 only, no probabilities; must reproduce experiment 05's MPS masks")
    parser.add_argument("--case-limit", type=b05.case_limit_value, help="Smoke test: first N sorted cases")
    parser.add_argument("--run-name", help="Default: pool<N>, parity_fold4, or smoke_pool<N>")
    parser.add_argument("--check-only", action="store_true", help="Verify inputs and print the command; write nothing")
    args = parser.parse_args(argv)
    if args.parity_check:
        require(args.pool in (None, 588), "The parity check uses pool 588")
        args.pool = 588
    if args.pool is None:
        parser.error("--pool is required unless --parity-check is used")
    settings = pool_settings(args.pool)
    folds = (4,) if args.parity_check else tuple(CONFIG["folds"])
    if args.parity_check:
        mode = "parity"
    else:
        mode = "full" if settings["timing"] == "full" else "single"
    run_name = args.run_name or ("parity_fold4" if args.parity_check else
                                 f"smoke_pool{args.pool}" if args.case_limit else f"pool{args.pool}")
    archive = (REPO / CONFIG["source_archive"]).resolve()
    raw, results = archive / "nnUNet_raw", archive / "nnUNet_results"
    output = (RUNS_ROOT / run_name).resolve()
    predictions = (PREDICTIONS_ROOT / run_name).resolve()
    inference = CONFIG["inference"]
    try:
        for directory in (output, predictions):
            require(not directory.exists() or (directory.is_dir() and not any(directory.iterdir())),
                    f"Output directory must be new or empty: {directory}")
        cases, case_lists, sizes = check_test_set(raw, args.case_limit)
        evidence = check_checkpoints(results, args.pool, folds)
        require(version("nnunetv2") == "2.8.1" and version("torch").split("+")[0] == "2.14.1",
                "Match the archived environment: nnunetv2==2.8.1 and torch==2.14.1")
        plan_sha256 = check_plan_lock(lock=False)
        if not args.check_only:
            import torch
            require(platform.system() == "Darwin", "Experiment 07 runs on the MacBook")
            require(torch.backends.mps.is_available(), "MPS is not available")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    command = [sys.executable, "-B", str(BENCHMARK), "--nnunet-raw", str(raw),
               "--output-dir", str(output / "inference"), "--predictions-dir", str(predictions),
               "--device", inference["device"], "--pool", str(args.pool),
               "--dataset-id", str(settings["dataset_id"]), "--folds", *(str(f) for f in folds),
               "--mode", mode, "--throughput-repeats", str(inference["throughput_repeats"]),
               "--latency-repeats", str(inference["latency_repeats"]),
               "--warmup-images", str(inference["warmup_images"])]
    if args.case_limit is not None:
        command.extend(("--case-limit", str(args.case_limit)))
    if args.check_only:
        print(f"Verified pool {args.pool}, folds {list(folds)}, mode {mode}; "
              f"{len(cases)} of 147 held-out cases; analysis plan {plan_sha256[:12]}. No files written.")
        print(shlex.join(command))
        return

    if not args.parity_check and args.case_limit is None:
        check_plan_lock(lock=True)
    env = os.environ.copy()
    env.update(nnUNet_raw=str(raw), nnUNet_results=str(results),
               nnUNet_preprocessed=str(archive / "nnUNet_preprocessed"),
               nnUNet_extTrainer=str(REPO / CONFIG["trainer_dir"]),
               DATA_EFFICIENCY_EPOCHS=str(CONFIG["epochs"]), nnUNet_compile=inference["nnunet_compile"])
    output.mkdir(parents=True, exist_ok=True)
    run_settings = {
        "experiment": CONFIG["experiment"], "run_name": run_name, "mode": mode, "pool": args.pool,
        "folds": list(folds), "checkpoint": CONFIG["checkpoint"], "seed": CONFIG["seed"],
        "device": inference["device"], "status": "running", "case_count": len(cases),
        "full_test_cohort": len(cases) == 147, "predictions_dir": str(predictions),
        "checkpoints": evidence, "analysis_plan_sha256": plan_sha256,
        "config_sha256": r05.file_sha256(HERE / "config.json"),
        "benchmark_sha256": r05.file_sha256(BENCHMARK), "runner_sha256": r05.file_sha256(Path(__file__)),
        "exp05_benchmark_sha256": r05.file_sha256(Path(b05.__file__)),
        "hardware": r05.mac_hardware(), "platform": platform.platform(), "python": sys.version,
        "command": command, "compile": False, "mps_fallback": env.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "energy": None, "energy_note": "No Mac energy telemetry collected; not estimated from TDP",
        "start_utc": datetime.now(timezone.utc).isoformat(),
    }
    packages = sorted(f"{dist.metadata['Name']}=={dist.version}" for dist in distributions())
    (output / "environment_packages.txt").write_text("\n".join(packages) + "\n")
    b05.write_json(output / "run_settings.json", run_settings)
    started = time.monotonic()
    try:
        with (output / "benchmark.log").open("w") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)
        device = inference["device"]
        checks = {}
        if mode == "parity":
            reference = REPO / CONFIG["exp05_reference"]["mps_masks"]
            differing = compare_masks(predictions / f"predictions_{device}_repeat1", reference, sizes)
            checks["parity_differing_cases_vs_exp05_mps"] = differing
            require(not differing, f"Fold-4 masks differ from experiment 05's MPS masks: {differing}")
        else:
            probabilities = predictions / f"predictions_{device}_probabilities"
            checks["probability_problems"] = check_probabilities(probabilities, sizes)
            checks["probabilities_npz_bytes"] = directory_bytes(probabilities, ".npz")
            if mode == "full":
                first = predictions / f"predictions_{device}_repeat1"
                for repeat in range(2, inference["throughput_repeats"] + 1):
                    checks[f"repeat{repeat}_differing_cases_vs_repeat1"] = compare_masks(
                        first, predictions / f"predictions_{device}_repeat{repeat}", sizes)
                checks["probabilities_pass_differing_cases_vs_repeat1"] = compare_masks(first, probabilities, sizes)
            require(not checks["probability_problems"], "Saved probabilities failed checks; see run_settings.json")
            require(not any(value for key, value in checks.items() if key.endswith("_vs_repeat1")),
                    "Ensemble masks differ between passes; see run_settings.json")
        run_settings["checks"] = checks
        run_settings["status"] = "completed"
    except BaseException as error:
        run_settings.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        run_settings["end_utc"] = datetime.now(timezone.utc).isoformat()
        run_settings["wall_seconds"] = time.monotonic() - started
        b05.write_json(output / "run_settings.json", run_settings)
    label = "full cohort" if len(cases) == 147 else "SMOKE TEST ONLY"
    print(f"Completed {run_name}: pool {args.pool}, folds {list(folds)}, {len(cases)} images ({label}); {output}")


if __name__ == "__main__":
    main()
