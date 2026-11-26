import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image


sweep = importlib.import_module(
    "analysis.01_training_efficiency.noise_floor_analysis.noise_floor_analysis"
)


class ValidationSweepTests(unittest.TestCase):
    def test_component_threshold_is_inclusive_and_uses_eight_connectivity(self):
        mask = np.zeros((200, 200), dtype=bool)
        mask[0, 0] = mask[1, 1] = True
        np.testing.assert_array_equal(sweep.retained_mass_mask(mask, 0), mask)
        np.testing.assert_array_equal(sweep.retained_mass_mask(mask, 0.00005), mask)
        self.assertFalse(sweep.retained_mass_mask(mask, 0.0001).any())

    def make_cases(self, root):
        cases = []
        for index, mass_present in enumerate((True, True, False)):
            reference = np.zeros((200, 200), dtype=np.uint8)
            prediction = np.zeros_like(reference)
            if mass_present:
                reference[10:12, 10:12] = 2
                if index == 0:
                    prediction[:] = reference
            else:
                prediction[10:12, 10:12] = 2
                prediction[100, 100] = 2
            prediction_path = root / f"prediction_{index}.png"
            reference_path = root / f"reference_{index}.png"
            Image.fromarray(prediction).save(prediction_path)
            Image.fromarray(reference).save(reference_path)
            cases.append({
                "image_id": str(index), "fold": index,
                "mass_present": mass_present,
                "prediction_path": prediction_path,
                "reference_path": reference_path,
            })
        return cases

    def test_losses_use_unfiltered_baseline_and_normals_count_images_and_components(self):
        with tempfile.TemporaryDirectory() as directory:
            validation = sweep.sweep_validation(self.make_cases(Path(directory)))
        self.assertEqual(validation["image_count"], 3)
        self.assertEqual(validation["mass_present_count"], 2)
        self.assertEqual(validation["normal_count"], 1)
        self.assertEqual(validation["aul_mean_area_px"], 40000)
        self.assertEqual(validation["baseline_detected"], dict.fromkeys(sweep.CRITERIA, 1))
        rows = {row["fraction"]: row for row in validation["results"]}
        self.assertEqual(rows[0]["normal_fp_images"], 1)
        self.assertEqual(rows[0]["normal_fp_components"], 2)
        self.assertEqual(rows[0.00005]["normal_fp_images"], 1)
        self.assertEqual(rows[0.00005]["normal_fp_components"], 1)
        self.assertEqual(rows[0.0002]["normal_fp_images"], 0)
        self.assertEqual(rows[0.0002]["normal_fp_components"], 0)
        self.assertEqual(validation["selected_floor_normals"],
                         [{"image_id": "2", "fold": 2, "flagged": False}])
        for criterion in sweep.CRITERIA:
            self.assertEqual(rows[0][f"{criterion}_lost"], 0)
            self.assertEqual(rows[0.0001][f"{criterion}_lost"], 0)
            self.assertEqual(rows[0.0002][f"{criterion}_lost"], 1)

    def test_rejects_reference_presence_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            cases = self.make_cases(Path(directory))
            cases[0]["mass_present"] = False
            with self.assertRaisesRegex(ValueError, "mass presence"):
                sweep.sweep_validation(cases)

    def test_rejects_mask_shape_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            cases = self.make_cases(Path(directory))
            Image.fromarray(np.zeros((2, 2), dtype=np.uint8)).save(cases[0]["prediction_path"])
            with self.assertRaisesRegex(ValueError, "dimensions"):
                sweep.sweep_validation(cases)

    def test_writes_comparison_first_and_preserves_sweeps_in_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            validation = sweep.sweep_validation(self.make_cases(root))
            results = [{
                "fraction": 0.0003, "aul_average_px": 176,
                **{f"{criterion}_lost": 0 for criterion in sweep.CRITERIA},
            }]
            comparison = {"results": [{
                "fraction": fraction,
                "criteria": [{"criterion": "Presence", "detection_rate": "0.959 ± 0.013",
                              "fp_per_image": None, "fp_per_normal_image": "0.170 ± 0.084"}],
            } for fraction in sweep.COMPARISON_FRACTIONS]}
            pooled = {
                "floor_fraction": 0.0003, "test_normal_count": 20, "oof_normal_count": 80,
                "test_rate": "0.150 ± 0.100", "pooled_rate": "0.133 ± 0.041",
                "folds": [{"fold": 0, "test_fp_images": 3, "test_normal_count": 20,
                           "oof_fp_images": 1, "oof_normal_count": 16, "pooled_rate": 4 / 36}],
            }
            with patch.object(sweep, "SCRIPT_DIR", root):
                sweep.write_markdown(results, 589926, "snapshot", 5, validation, comparison, pooled)
                sweep.write_json(results, 589926, "snapshot", 5, validation, comparison, pooled)
            text = (root / "noise_floor_analysis.md").read_text()
            self.assertLess(text.index("| Criterion"), text.index("## Out-of-fold validation"))
            self.assertLess(text.index("## Out-of-fold validation"), text.index("| Fraction"))
            self.assertLess(text.index("| Fraction"), text.index("## Existing internal test sweep"))
            self.assertIn("| Presence | 0.959 ± 0.013 | N/A | 0.170 ± 0.084 |", text)
            self.assertIn("test-informed, not independent validation", text)
            self.assertIn("| 0.00030 | 176 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |", text)
            self.assertLess(text.index("## Pooled normal FP rate (0.0003 floor, n=100)"),
                            text.index("## Existing internal test sweep"))
            self.assertIn("| 0 | 3/20 | 1/16 | 0.111 |", text)
            self.assertIn("Pooled FP rate: 0.133 ± 0.041", text)
            payload = json.loads((root / "noise_floor_analysis.json").read_text())
            self.assertEqual(payload["results"], results)
            self.assertEqual(payload["validation"], validation)
            self.assertEqual(payload["test_comparison"], comparison)
            self.assertEqual(payload["pooled_normal_fp"], pooled)


class TestPooledNormalFp(unittest.TestCase):
    def setUp(self):
        test_flags = {0: 3, 1: 5, 2: 5, 3: 1, 4: 1}
        self.rows = [SimpleNamespace(
            experiment_name="data_efficiency", evaluation_split="test",
            training_set_size=588, checkpoint="final", fold=fold,
            image_id=f"test_{index}", mass_present=False,
            triage_detection_flag=index < test_flags[fold],
        ) for fold in range(5) for index in range(20)]
        self.rows.append(SimpleNamespace(
            experiment_name="data_efficiency", evaluation_split="test",
            training_set_size=588, checkpoint="final", fold=0,
            image_id="mass", mass_present=True, triage_detection_flag=True,
        ))
        oof_flags = {0: 0, 1: 2, 2: 0, 3: 4, 4: 3}
        self.validation = {"selected_floor_normals": [
            {"image_id": f"oof_{fold}_{index}", "fold": fold, "flagged": index < oof_flags[fold]}
            for fold in range(5) for index in range(16)
        ]}

    def test_pools_each_folds_test_and_out_of_fold_normals(self):
        pooled = sweep.pooled_normal_fp(self.rows, self.validation)
        self.assertEqual(pooled["test_normal_count"], 20)
        self.assertEqual(pooled["oof_normal_count"], 80)
        self.assertEqual([fold["test_fp_images"] for fold in pooled["folds"]], [3, 5, 5, 1, 1])
        self.assertEqual([fold["oof_fp_images"] for fold in pooled["folds"]], [0, 2, 0, 4, 3])
        self.assertEqual([fold["pooled_rate"] for fold in pooled["folds"]],
                         [3 / 36, 7 / 36, 5 / 36, 5 / 36, 4 / 36])
        self.assertEqual(pooled["test_rate"], "0.150 ± 0.100")
        self.assertEqual(pooled["pooled_rate"], "0.133 ± 0.041")

    def test_rejects_overlapping_test_and_out_of_fold_normals(self):
        self.validation["selected_floor_normals"][0]["image_id"] = "test_0"
        with self.assertRaisesRegex(ValueError, "overlap"):
            sweep.pooled_normal_fp(self.rows, self.validation)

    def test_rejects_normal_predicted_by_two_folds(self):
        self.validation["selected_floor_normals"][16]["image_id"] = "oof_0_0"
        with self.assertRaisesRegex(ValueError, "more than one fold"):
            sweep.pooled_normal_fp(self.rows, self.validation)

    def test_rejects_fold_missing_a_test_normal(self):
        self.rows = [row for row in self.rows if (row.fold, row.image_id) != (2, "test_0")]
        with self.assertRaisesRegex(ValueError, "every test normal"):
            sweep.pooled_normal_fp(self.rows, self.validation)


class TestComparisonTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for fold in range(5):
            for index in range(147):
                row = dict(
                    experiment_name="data_efficiency", evaluation_split="test",
                    training_set_size=588, checkpoint="final", epoch=150,
                    fold=fold, seed=42, encoder="nnunet", configuration_id=str(fold),
                    image_id=str(index), prediction_path=f"predictions/{fold}/{index}.png",
                    mass_present=index < 127,
                    pathology="malignant" if index < 87 else "benign" if index < 127 else "normal",
                    triage_detection_flag=index < 127,
                )
                for _, flag, fp in sweep.REPORT.DETECTION_CRITERIA:
                    row[flag] = True if index < 127 else None
                    row[fp] = 0
                self.rows.append(SimpleNamespace(**row))
        self.cases = [{"image_id": str(index)} for index in range(147)]

    def evaluate(self, config, case):
        self.assertEqual(config["prediction_directory"], sweep.PROJECT_ROOT / "predictions" / str(config["fold"]))
        row = vars(self.rows[config["fold"] * 147 + int(case["image_id"])]).copy()
        if sweep.builder.MIN_PRED_AREA_FRACTION == 0.0002 and not row["mass_present"]:
            row["triage_detection_flag"] = config["fold"] > 0
            for _, _, fp in sweep.REPORT.DETECTION_CRITERIA:
                row[fp] = 2 if config["fold"] > 0 else 0
        return row

    def test_selection_aggregation_and_restoration(self):
        excluded = SimpleNamespace(**{**vars(self.rows[0]), "checkpoint": "best"})
        original = sweep.builder.MIN_PRED_AREA_FRACTION
        with patch.object(sweep.builder, "load_test_cases", return_value=self.cases), patch.object(
            sweep.builder, "evaluate_case", side_effect=self.evaluate,
        ) as evaluate:
            comparison = sweep.compare_test_floors([*self.rows, excluded])
        self.assertEqual(evaluate.call_count, 1470)
        self.assertEqual(sweep.builder.MIN_PRED_AREA_FRACTION, original)
        self.assertEqual(comparison["row_count"], 735)
        baseline, candidate = comparison["results"]
        self.assertEqual(baseline["criteria"][0]["fp_per_normal_image"], "0.000 ± 0.000")
        self.assertEqual(candidate["criteria"][0]["fp_per_normal_image"], "0.800 ± 0.447")
        self.assertIsNone(candidate["criteria"][0]["fp_per_image"])
        self.assertEqual(len(candidate["criteria"]), 7)
        for criterion in candidate["criteria"][1:]:
            self.assertEqual(criterion["detection_rate"], "1.000 ± 0.000")
            self.assertEqual(criterion["fp_per_image"], "0.218 ± 0.122")

    def test_every_baseline_field_is_checked_and_floor_restored_on_failure(self):
        fields = ["triage_detection_flag"]
        fields.extend(field for _, flag, fp in sweep.REPORT.DETECTION_CRITERIA for field in (flag, fp))
        original = sweep.builder.MIN_PRED_AREA_FRACTION
        for field in fields:
            with self.subTest(field=field):
                def mismatch(config, case):
                    row = self.evaluate(config, case)
                    row[field] = 99
                    return row
                with patch.object(sweep.builder, "load_test_cases", return_value=self.cases), patch.object(
                    sweep.builder, "evaluate_case", side_effect=mismatch,
                ), self.assertRaisesRegex(AssertionError, field):
                    sweep.compare_test_floors(self.rows)
                self.assertEqual(sweep.builder.MIN_PRED_AREA_FRACTION, original)

    def test_rejects_incomplete_cohort(self):
        with patch.object(sweep.builder, "load_test_cases", return_value=self.cases):
            with self.assertRaisesRegex(ValueError, "cohort"):
                sweep.compare_test_floors(self.rows[:-1])


class ValidationInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.archive = Path(self.temp.name)
        self.raw = self.archive / "nnUNet_raw" / sweep.VALIDATION_DATASET
        self.raw.mkdir(parents=True)
        labels = self.raw / "labelsTr"
        labels.mkdir()
        mapping = [
            {"case_name": f"case_{index}", "split": "train", "fold": index % 5,
             "category": "Normal" if index == 0 else "Benign", "scales": [588]}
            for index in range(588)
        ]
        mapping.append({"case_name": "test_case", "split": "test", "category": "Normal"})
        (self.raw / "case_mapping.json").write_text(json.dumps(mapping))
        self.splits = sweep.folds_for_scale(mapping, 588)
        self.splits_path = (
            self.archive / "nnUNet_preprocessed" / sweep.VALIDATION_DATASET / "splits_final.json"
        )
        self.splits_path.parent.mkdir(parents=True)
        self.splits_path.write_text(json.dumps(self.splits))
        model = self.archive / "nnUNet_results" / sweep.VALIDATION_DATASET / (
            f"{sweep.VALIDATION_TRAINER}__nnUNetPlans__2d"
        )
        self.fold_dirs = []
        for fold, split in enumerate(self.splits):
            fold_dir = model / f"fold_{fold}"
            self.fold_dirs.append(fold_dir)
            predictions = fold_dir / "validation"
            predictions.mkdir(parents=True)
            metadata = {"checkpoints": {"checkpoint_final.pth": {
                "current_epoch": 150, "fold": fold, "trainer_name": sweep.VALIDATION_TRAINER,
            }}}
            (fold_dir / "checkpoint_metadata.json").write_text(json.dumps(metadata))
            for image_id in split["val"]:
                (predictions / f"{image_id}.png").touch()
                (labels / f"{image_id}.png").touch()

    def test_exactly_one_held_out_prediction_per_development_image(self):
        cases = sweep.load_validation_cases(self.archive)
        self.assertEqual(len(cases), 588)
        self.assertEqual(len({case["image_id"] for case in cases}), 588)
        self.assertEqual(sum(not case["mass_present"] for case in cases), 1)
        for case in cases:
            self.assertIn(case["image_id"], self.splits[case["fold"]]["val"])
            self.assertNotIn(case["image_id"], self.splits[case["fold"]]["train"])

    def test_rejects_wrong_split(self):
        self.splits[0]["val"].append("test_case")
        self.splits_path.write_text(json.dumps(self.splits))
        with self.assertRaisesRegex(ValueError, "fold assignments"):
            sweep.load_validation_cases(self.archive)

    def test_rejects_missing_prediction(self):
        image_id = self.splits[0]["val"][0]
        (self.fold_dirs[0] / "validation" / f"{image_id}.png").unlink()
        with self.assertRaisesRegex(ValueError, "held-out cases"):
            sweep.load_validation_cases(self.archive)

    def test_rejects_wrong_checkpoint(self):
        path = self.fold_dirs[0] / "checkpoint_metadata.json"
        metadata = json.loads(path.read_text())
        metadata["checkpoints"]["checkpoint_final.pth"]["current_epoch"] = 1000
        path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            sweep.load_validation_cases(self.archive)


if __name__ == "__main__":
    unittest.main()
