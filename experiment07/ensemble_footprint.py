#!/usr/bin/env python3
"""Footprint of one model and of the five-fold ensemble, for each experiment-02 pool.

Run from the repository root:
    .venv/bin/python -B experiment07/ensemble_footprint.py

Reuses analysis/compute_efficiency/model_footprint/model_footprint.py unchanged:
each final checkpoint is verified against its metadata and its network weights are
saved weights-only (no optimizer state) to a temporary file to measure bytes.
Writes experiment07/results/footprint.json. No inference.
"""

import importlib
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
footprint = importlib.import_module("analysis.compute_efficiency.model_footprint.model_footprint")

CONFIG = json.loads((HERE / "config.json").read_text())
OUTPUT = HERE / "results" / "footprint.json"


def measure_pool(archive, pool, dataset_name, scratch):
    results, plans, dataset, info = footprint.load_pool(archive, pool, dataset_name)
    folds = {}
    for fold in CONFIG["folds"]:
        path = results / f"fold_{fold}" / CONFIG["checkpoint"]
        saved = footprint.read_json(path.parent / "checkpoint_metadata.json")["checkpoints"][CONFIG["checkpoint"]]
        record = footprint.measure_checkpoint(path, saved, fold, "final", plans, dataset, scratch)
        folds[str(fold)] = {key: record[key] for key in (
            "completed_epochs", "checkpoint_sha256", "full_checkpoint_bytes", "parameters",
            "weights_fp32_bytes", "weights_fp16_bytes")}
    full = [record["full_checkpoint_bytes"] for record in folds.values()]
    weights = [record["weights_fp32_bytes"] for record in folds.values()]
    return {
        "pool": pool, "patch_size": info["patch_size"], "folds": folds,
        "single_model_full_checkpoint_bytes_mean": sum(full) / len(full),
        "single_model_fp32_weights_bytes_mean": sum(weights) / len(weights),
        "ensemble_full_checkpoint_bytes": sum(full),
        "ensemble_fp32_weights_bytes": sum(weights),
    }


def main():
    archive = REPO / CONFIG["source_archive"]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "definition": "Full checkpoint = nnU-Net training checkpoint file (weights, optimizer state, "
                      "training metadata). FP32 weights = torch.save of the strictly loaded network "
                      "state dict only. Ensemble = sum over folds 0-4; no tensors are shared.",
        "pools": {},
    }
    with tempfile.TemporaryDirectory(prefix="exp07_footprint_", dir=HERE) as scratch:
        for pool, settings in CONFIG["pools"].items():
            print(f"Measuring pool {pool}...", flush=True)
            report["pools"][pool] = measure_pool(archive, int(pool), settings["dataset_name"], Path(scratch))
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
