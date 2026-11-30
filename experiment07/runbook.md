# Experiment 07: five-fold ensembling ablation of experiment 02

Inference only, on the MacBook (MPS), with experiment 05's settings. Ensembles of the experiment-02 final checkpoints (folds 0–4) for pools 588, 294, 147 and 74, tested on the 147 held-out AUL images. Pre-specification: `STUDY_LOG.md`. Analysis plan: `analysis_plan.md` (hash-locked on the first real run).

Run every command from the repository root. Keep runs sequential, on AC power, with no competing workloads. Every run verifies the five checkpoints' SHA-256/size/epoch against `checkpoint_metadata.json` and refuses to write into a non-empty output directory.

## 1. Tests and input checks (no inference, nothing written)

```sh
.venv/bin/python -B -m unittest discover -s experiment07 -p 'test_*.py'
for pool in 588 294 147 74; do .venv/bin/python -B experiment07/ensemble_runner.py --pool $pool --check-only; done
```

## 2. Parity check (~3 min)

Runs the experiment-07 code path with fold 4 only. It must reproduce experiment 05's archived MPS masks exactly, showing that the only remaining change is the fold list.

```sh
caffeinate -i .venv/bin/python -B experiment07/ensemble_runner.py --parity-check
```

## 3. Smoke test (~3 min)

```sh
caffeinate -i .venv/bin/python -B experiment07/ensemble_runner.py --pool 588 --case-limit 2
```

## 4. Ensemble runs (~1 h 45 min total)

```sh
caffeinate -i .venv/bin/python -B experiment07/ensemble_runner.py --pool 588   # full experiment-05 timing, ~1 h
caffeinate -i .venv/bin/python -B experiment07/ensemble_runner.py --pool 294   # one pass, ~13 min
caffeinate -i .venv/bin/python -B experiment07/ensemble_runner.py --pool 147
caffeinate -i .venv/bin/python -B experiment07/ensemble_runner.py --pool 74
```

Pool 588: process-cold first case, 3 warm-up images, one warmed latency pass, three timed batch runs, then one untimed pass that saves probabilities. The runner checks that all passes give identical masks. Other pools: one pass that saves probabilities. Every probability map must sum to 1 and its argmax must equal the saved mask.

A failed run leaves its logs; rerun into new directories with `--run-name` (the analysis script expects `pool<N>`, so move a failed directory aside rather than renaming the good one).

## 5. Footprint and report (~10 min)

```sh
.venv/bin/python -B experiment07/ensemble_footprint.py
.venv/bin/python -B experiment07/ensemble_comparison.py
```

## Outputs

- `runs/<run>/`: `run_settings.json` (checkpoint hashes, hardware, checks, status, wall time), `environment_packages.txt`, `benchmark.log`, and `inference/` (latency, throughput, per-pass timing JSON and logs).
- `predictions/<run>/predictions_mps_<pass>/`: masks and nnU-Net sidecars; `predictions_mps_probabilities/` also holds `.npz` probabilities (softmax of the averaged fold logits) and `.pkl` properties.
- `results/footprint.json`, `results/ensemble_predictions.csv` (study schema, ensemble rows only), `results/ensemble_comparison.{md,json}`.

The frozen predictions dataset is read, never modified.
