"""Tests for experiment 07. Run from the repository root:
    .venv/bin/python -B -m unittest discover -s experiment07 -p 'test_*.py'
No inference is performed.
"""

import importlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import ensemble_benchmark  # noqa: E402
import ensemble_comparison  # noqa: E402
import ensemble_runner  # noqa: E402

b05 = importlib.import_module("experiments.05_prediction_efficiency.benchmark_inference")
EXP02_FOLD4 = (REPO / "archives/02_data_efficiency/repo/logs/02_data_efficiency/predictions/size588/fold4")


class CommandTests(unittest.TestCase):
    def test_fold4_command_is_identical_to_experiment05(self):
        ours = ensemble_benchmark.build_predict_command("in", "out", "mps", dataset_id=1, folds=(4,))
        self.assertEqual(ours, b05.build_predict_command("in", "out", "mps"))

    def test_ensemble_command_changes_only_folds_dataset_and_probabilities(self):
        ours = ensemble_benchmark.build_predict_command("in", "out", "mps", dataset_id=3,
                                                        folds=(0, 1, 2, 3, 4), save_probabilities=True)
        reference = b05.build_predict_command("in", "out", "mps")
        f = ours.index("-f")
        self.assertEqual(ours[f + 1:f + 6], ["0", "1", "2", "3", "4"])
        self.assertEqual(ours[ours.index("-d") + 1], "3")
        self.assertEqual(ours[-1], "--save_probabilities")
        stripped = ours[:f + 1] + ["4"] + ours[f + 6:-1]
        stripped[stripped.index("-d") + 1] = "1"
        self.assertEqual(stripped, reference)

    def test_config_matches_experiment05_settings(self):
        inference = ensemble_runner.CONFIG["inference"]
        self.assertEqual((inference["preprocessing_workers"], inference["export_workers"]),
                         (b05.PREPROCESSING_WORKERS, b05.EXPORT_WORKERS))
        self.assertEqual((inference["step_size"], inference["use_mirroring"], inference["use_gaussian"]),
                         (0.5, True, True))
        self.assertEqual(ensemble_runner.CONFIG["trainer"], b05.TRAINER_NAME)
        self.assertEqual(ensemble_runner.CONFIG["checkpoint"], b05.CHECKPOINT)


class RuleTests(unittest.TestCase):
    """The user's worked examples for the pre-specified rule (baseline FP/normal 0.15)."""

    def test_fp_unchanged_needs_003(self):
        self.assertTrue(ensemble_comparison.improvement(0.93, 0.15, 0.90, 0.15)[1])
        self.assertFalse(ensemble_comparison.improvement(0.92, 0.15, 0.90, 0.15)[1])

    def test_fp_up_005_needs_008(self):
        self.assertTrue(ensemble_comparison.improvement(0.98, 0.20, 0.90, 0.15)[1])
        self.assertFalse(ensemble_comparison.improvement(0.97, 0.20, 0.90, 0.15)[1])

    def test_fp_down_005_needs_no_loss(self):
        self.assertTrue(ensemble_comparison.improvement(0.90, 0.10, 0.90, 0.15)[1])
        self.assertFalse(ensemble_comparison.improvement(0.89, 0.05, 0.90, 0.15)[1])


class PlanLockTests(unittest.TestCase):
    def test_lock_records_then_rejects_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            plan, lock = Path(directory) / "plan.md", Path(directory) / "plan.lock"
            plan.write_text("plan")
            with mock.patch.object(ensemble_runner, "PLAN", plan), mock.patch.object(ensemble_runner, "PLAN_LOCK", lock):
                ensemble_runner.check_plan_lock(lock=False)
                self.assertFalse(lock.exists())
                ensemble_runner.check_plan_lock(lock=True)
                self.assertTrue(lock.exists())
                plan.write_text("edited plan")
                with self.assertRaises(ValueError):
                    ensemble_runner.check_plan_lock()


class ProbabilityCheckTests(unittest.TestCase):
    def test_accepts_nnunet_2d_layout_and_rejects_mismatch(self):
        import numpy as np
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            mask = np.array([[0, 1], [2, 2]], dtype=np.uint8)
            Image.fromarray(mask).save(directory / "case.png")
            probabilities = np.eye(3, dtype=np.float32)[mask].transpose(2, 0, 1)[:, None]
            np.savez_compressed(directory / "case.npz", probabilities=probabilities)
            self.assertEqual(ensemble_runner.check_probabilities(directory, {"case": (2, 2)}), [])
            np.savez_compressed(directory / "case.npz", probabilities=probabilities[::-1])
            self.assertEqual(len(ensemble_runner.check_probabilities(directory, {"case": (2, 2)})), 1)


@unittest.skipUnless(EXP02_FOLD4.is_dir(), "experiment 02 archive not available")
class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        baselines, _ = ensemble_comparison.load_baselines()
        cls.pool588 = baselines[588]

    def test_reused_evaluation_reproduces_frozen_rows(self):
        bpd = ensemble_comparison.bpd
        cases = bpd.load_test_cases(REPO / "archives/02_data_efficiency")
        frozen = {row.image_id: row for row in self.pool588 if row.fold == 4}
        config = {"experiment_name": "data_efficiency", "evaluation_split": "test",
                  "configuration_id": "check", "training_set_size": 588, "seed": 42, "fold": 4,
                  "epoch": 150, "checkpoint": "final", "encoder": "PlainConvUNet",
                  "prediction_directory": EXP02_FOLD4}
        fields = ("triage_detection_flag", "overlap_detection_iou_00_flag", "centroid_detection_deq_100_flag",
                  "overlap_detection_iou_02_fp_count", "unmatched_retained_component_count", "liver_dice")
        for case in cases:
            row = bpd.evaluate_case(config, case)
            for field in fields:
                expected = getattr(frozen[case["image_id"]], field)
                if isinstance(expected, float):
                    self.assertAlmostEqual(row[field], expected, places=4)
                else:
                    self.assertEqual(row[field], expected, (case["image_id"], field))

    def test_comparison_with_one_fold_as_stand_in_ensemble(self):
        stand_in = [row for row in self.pool588 if row.fold == 4]
        metrics = ensemble_comparison.pool_metrics(stand_in, self.pool588)
        presence = metrics["malignant detection, presence"]
        self.assertEqual(presence["n_images"], 87)
        self.assertAlmostEqual(presence["difference"], presence["ensemble"] - presence["single_fold_mean"])
        self.assertEqual(metrics["FP rate on normal images"]["n_images"], 20)
        self.assertEqual(metrics["liver Dice"]["n_images"], 147)
        rule = ensemble_comparison.prespecified_rule({pool: metrics for pool in ensemble_comparison.POOLS})
        self.assertEqual(len(rule["rows"]), 12)


if __name__ == "__main__":
    unittest.main()
