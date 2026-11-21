import importlib
import json
from pathlib import Path
import tempfile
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

    def test_writes_validation_first_and_preserves_test_results_in_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            validation = sweep.sweep_validation(self.make_cases(root))
            results = [{
                "fraction": 0.0003, "aul_average_px": 176,
                **{f"{criterion}_lost": 0 for criterion in sweep.CRITERIA},
            }]
            with patch.object(sweep, "SCRIPT_DIR", root):
                sweep.write_markdown(results, 589926, "snapshot", 5, validation)
                sweep.write_json(results, 589926, "snapshot", 5, validation)
            text = (root / "noise_floor_analysis.md").read_text()
            self.assertLess(text.index("| Fraction"), text.index("## Existing internal test sweep"))
            self.assertIn("| 0.00030 | 176 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |", text)
            payload = json.loads((root / "noise_floor_analysis.json").read_text())
            self.assertEqual(payload["results"], results)
            self.assertEqual(payload["validation"], validation)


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
