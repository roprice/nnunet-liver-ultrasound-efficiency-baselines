# Final audits

This checklist records the checks performed before submission and public release.

- **Commit audited:** `eb024a682adbf7faa643fe1aa2f76539af83bd07`
- **Frozen prediction dataset:** `eb8bd31e22f0` (schema 5; dataset snapshot ID, not a Git commit)
- **Submission tag:** `final-audit` (create after the audits)

Record the date, outcome, and evidence for each audit. Link to shareable evidence in `audits/`; keep raw redaction and secret-scan logs private.

## 1. Clean-room reproduction

Audit run: 2026-12-10 UTC. The follow-up figure commit is `a3e81eb`; the counts below describe the audited commit.

- [x] Built a fresh environment from `experiment07/runs/pool588/environment_packages.txt`: Python 3.14.8, macOS 15.8.3 arm64, macOS SDK 15.5, system zoneinfo, and CPU-only plots with Matplotlib Agg. All 86 saved package pins matched; `pip check` passed.
- [x] Verified snapshot `eb8bd31e22f0` (schema 5): the CSV and manifest matched the freeze tag byte for byte, and all 241 configuration counts matched (73,062 rows).
- [x] Ran 30 analysis entry points (31 invocations, all exit 0) without retraining or inference. Regenerated outputs were separate from committed references. The [run log](audits/clean-room/runs.json) records commands, exit statuses, and paths.
- [x] Compared 83 outputs: 62 exact, 13 normalized, 8 strict mismatches, 0 blocked with local inputs. See [per-file comparisons](audits/clean-room/comparisons.tsv) and [findings](audits/clean-room/findings.txt). Displayed values were compared exactly; unrounded floats used an absolute and relative tolerance of `1e-12`. Follow-up regenerated both Experiment 02 figures with the manuscript metrics and synchronized the paper PDFs byte for byte. The four provenance-only mismatches were accepted.
- [ ] **Public reproduction pending the Zenodo upload and input access instructions.** The [archive manifest](audits/archive_manifest.tsv) identifies all locally read archive inputs and flags SMC-derived files and raw SMC images. Raw SMC images will not be redistributed; the affected panels need a documented route to the original data. Some runner outputs are archived under different paths: manual transfers land in `archives_staging/` before placement in `archives/`, Experiment 05 logs are read from `archives/05_prediction_efficiency/logs/`, and Experiment 07 regenerates into `experiment07/results/` for comparison with `experiment07/analysis/`.

## 2. Manuscript and Methods verification

- [ ] Extract every quantitative claim from the LaTeX text, tables, and captions. Map each to its source report and line, row, or cell. Verify that presentation edits did not change underlying values.
- [ ] Recalculate hand-derived numbers: gaps or differences, Wilson intervals, sums, the 1-in-7 figure, and the hypothetical calculation. Record the inputs, formulas, and rounding.
- [ ] Check the implementation against the Methods: noise floor and connectivity; IoU scored per retained mass area; centroid distance relative to equivalent diameter; the ≥3-of-5 majority vote; agreement coverage; and the patient-weighted rate.
- [ ] Have a separate reviewer or agent recompute 5–10 headline results without seeing the analysis implementation or expected answers. Give them the Methods and frozen prediction rows, plus separate ensemble inputs where needed. Compare results afterward. Targets include 0.956, 0.15, per-fold counts, 43/43 at four images, 0.92 patient-weighted, and the ensemble tally of 6 of 12.
- [ ] Verify that manuscript figures use the regenerated data and that every LaTeX `\path{}` reference resolves in the release or its documented inputs. Check `experiment07/analysis/ensemble_predictions.csv` explicitly; a different folder convention is fine if the path exists.

## 3. Data integrity and release materials

- [ ] Hash the actual images and check that no held-out test image appears in any corresponding training fold or nested training subset. Check validation leakage within each fold separately. Document that exact hashes do not rule out resized or otherwise modified copies.
- [ ] Confirm that no raw SMC images are included in the public release or its reachable history. Verify what may be redistributed and put the applicable non-commercial terms beside any released SMC-derived files.
- [ ] Check file sizes and document how to obtain any large or restricted inputs that are not distributed with the repo.
- [ ] Verify the Apache 2.0 code `LICENSE`, the CC BY 4.0 notice for weights and predictions where applicable, the SMC terms, and the README. Add `CITATION.cff` if useful.

## 4. Public-release redaction and provenance

- [ ] Scan the release tree and all Git history reachable from branches and tags that will be public, using Gitleaks or TruffleHog for secrets. Look for Verda, Lyceum, and Hugging Face tokens, `.env` files, and private keys. Revoke or rotate any exposed credential immediately; separately decide whether the old material can safely remain in public history.
- [ ] Check the same release scope for Verda IP addresses and hostnames, username-bearing absolute paths, machine names, private notes, and other personal details. Read the study log as an outside reader would. Check old literature exports and checkpoints for abstract text that should not be redistributed.
- [ ] Verify that every cited commit is accessible to an unauthenticated reader once published, especially the prespecification commits. Verify `eb8bd31e22f0` separately against the released dataset and manifest.
- [ ] Before rewriting history or switching to a fresh repo, identify which cited commit hashes and links would stop resolving. Preserve the original private record and document how readers can verify the prespecifications. A redaction commit alone does not remove older copies.

## Release

- [ ] Resolve release blockers and record any remaining limitations. Commit the audit summary, and recheck any submission files changed since the audited commit.
- [ ] Create the single `release_v1.0` tag on the commit that matches the submitted manuscript. Point the manuscript’s repository link and the Hugging Face model card at that tag.
