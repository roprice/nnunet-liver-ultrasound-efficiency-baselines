import copy
import hashlib
import importlib
import json
import statistics
import unittest
from unittest.mock import patch
from types import SimpleNamespace

analysis = importlib.import_module(
    "analysis.06_external_validation.detection_rates_by_patient.detection_rates_by_patient"
)


class DetectionRatesByPatientTests(unittest.TestCase):
    def setUp(self):
        self.entries, self.flags = [], []
        for patient, class_name, diameter, flags in (
            ("small", "HCC", 1.9, [True]),
            ("boundary", "HCC", 2.0, [True, False]),
            ("missing", "HCC", None, [False, False, False]),
            ("Hem_87", "Hemangioma", None, [True] * 6),
        ):
            for flag in flags:
                case = f"opaque-image-{len(self.entries)}"
                self.entries.append({
                    "case": case, "patient": patient, "class": class_name,
                    "pathology": "malignant" if class_name == "HCC" else "benign",
                    "subset": "clean", "height": 512, "width": 640,
                    "source_relative_path": f"original_data/{class_name}/clean/{patient}/{case}.jpg",
                    "tumor_max_diameter_cm": diameter,
                })
                self.flags.append(flag)
        self.archived = {"schema_version": 1, "subsets": ["clean"], "case_count": 12,
                         "patient_count": 4, "cases": self.entries}
        self.rows = []
        for model in analysis.MODELS:
            for fold in analysis.FOLDS:
                for entry, flag in zip(self.entries, self.flags):
                    flagged = flag if fold % 2 == 0 else not flag
                    self.rows.append(SimpleNamespace(
                        experiment_name=model, evaluation_split="external_clean",
                        configuration_id=f"{model}_{fold}", training_set_size=588,
                        seed=42, checkpoint="final", epoch=150, encoder="PlainConvUNet",
                        fold=fold, image_id=entry["case"], pathology=entry["pathology"],
                        image_height_px=512, image_width_px=640, mass_present=True,
                        evaluation_unit="image",
                        original_data_path="dataset/" + entry["source_relative_path"],
                        triage_detection_flag=flagged,
                        retained_component_count=int(flagged),
                        predicted_mass_area_retained_px=100 * int(flagged),
                        mean_pairwise_positive_fold_retained_mask_iou=0.75 if flag else 0.0,
                    ))
        self.data = SimpleNamespace(rows=self.rows, snapshot_id="test")
        self.manifest = {"snapshot_id": "test", "schema_version": analysis.SCHEMA_VERSION}

    def test_uneven_views_distinguish_patient_image_and_majority_rates(self):
        patients = analysis.patient_groups(self.rows, self.archived)["data_efficiency", 0]
        self.assertEqual({patient.patient: (patient.n, patient.k) for patient in patients},
                         {"small": (1, 1), "boundary": (2, 1), "missing": (3, 0), "Hem_87": (6, 6)})
        result = analysis.summarize(patients)
        self.assertEqual(result["patient_weighted_fraction"], 0.625)
        self.assertEqual(result["image_weighted_rate"], 8 / 12)
        majority = statistics.mean(patient.k > patient.n / 2 for patient in patients)
        self.assertNotEqual(result["patient_weighted_fraction"], majority)
        self.assertEqual(result["any_image_rate"], 3 / 4)
        self.assertEqual(result["all_image_rate"], 2 / 4)

    def test_strict_size_boundary_and_missing_size_are_separate(self):
        patients = analysis.patient_groups(self.rows, self.archived)["data_efficiency", 0]
        expected = {"HCC<2cm": ["small"], "HCC<=2cm": ["small", "boundary"], "HCC>=2cm": ["boundary"],
                    "HCCmissingSize": ["missing"], "hemangioma": ["Hem_87"]}
        for cohort, names in expected.items():
            with self.subTest(cohort=cohort):
                self.assertEqual([patient.patient for patient in analysis.cohort_patients(patients, cohort)], names)

    def test_empty_cohort_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "empty patient cohort"):
            analysis.summarize([])

    def test_fold_outcomes_are_not_pooled_and_sd_is_sample_sd(self):
        groups = analysis.patient_groups(self.rows, self.archived)
        self.assertEqual(len(groups), 15)
        results = [analysis.summarize(groups["data_efficiency", fold]) for fold in analysis.FOLDS]
        self.assertEqual([result["any_image_rate"] for result in results], [0.75, 0.5, 0.75, 0.5, 0.75])
        self.assertEqual([result["all_image_rate"] for result in results], [0.5, 0.25, 0.5, 0.25, 0.5])
        report = analysis.build_report(self.data, self.manifest, json.dumps(self.archived).encode())
        self.assertIn("| 1 | 1 | 1 | 0.600 ± 0.548 | 0.600 ± 0.548 |", report)

    def test_view_tables_separate_cohorts_and_handle_empty_bins(self):
        report = analysis.build_report(self.data, self.manifest, json.dumps(self.archived).encode())
        self.assertNotIn("## Model summaries", report)
        self.assertNotIn("## View-count effects: combined cohort", report)
        _, hcc, small_hcc, hemangioma = report.split("## View-count effects: ")
        self.assertTrue(small_hcc.startswith("HCC cohort at ≤2.0 cm\n"))
        self.assertIn("| 2 | 1 | 2 | 1.000 ± 0.000 | 0.000 ± 0.000 |", small_hcc)
        self.assertIn("| 3 | 0 | 0 | NA | NA |", small_hcc)
        self.assertNotIn("| 6+ |", small_hcc)
        self.assertTrue(hemangioma.startswith("hemangioma cohort\n"))
        self.assertTrue(hcc.startswith("HCC cohort\n"))
        self.assertIn("patient-weighted presence-based detection averaged 50.00%", hcc)
        self.assertIn("| 6+ | 1 | 6 | 0.600 ± 0.548 | 0.600 ± 0.548 |", hemangioma)
        self.assertIn("| 1 | 0 | 0 | NA | NA |", hemangioma)
        self.assertIn("| 1 | 1 | 1 | 0.600 ± 0.548 | 0.600 ± 0.548 |", hcc)
        self.assertIn("| 2 | 1 | 2 | 1.000 ± 0.000 | 0.000 ± 0.000 |", hcc)
        self.assertIn("| 3 | 1 | 3 | 0.400 ± 0.548 | 0.400 ± 0.548 |", hcc)
        self.assertIn("| 4 | 0 | 0 | NA | NA |", hcc)
        self.assertIn("| 5 | 0 | 0 | NA | NA |", hcc)
        self.assertIn("| 6+ | 0 | 0 | NA | NA |", hcc)

    def test_agreement_columns_preserve_detection_rates(self):
        raw = json.dumps(self.archived).encode()
        report = analysis.build_report(self.data, self.manifest, raw)
        self.assertEqual(report.count("| agreement coverage | spatial agreement |"), 3)
        self.assertIn("| 2 | 1 | 2 | 1.000 ± 0.000 | 0.000 ± 0.000 | "
                      "2/2 (100.0%) images; 1/1 patients | 37.5% [37.5%, 37.5%] |", report)
        self.assertIn("| 3 | 1 | 3 | 0.400 ± 0.548 | 0.400 ± 0.548 | "
                      "3/3 (100.0%) images; 1/1 patients | 0.0% [0.0%, 0.0%] |", report)
        for row in self.rows:
            row.mean_pairwise_positive_fold_retained_mask_iou = 1.0
        changed = analysis.build_report(self.data, self.manifest, raw)
        def detection_cells(text):
            return [line.split("|")[:6] for line in text.splitlines() if line.startswith("|")]

        self.assertEqual(detection_cells(report), detection_cells(changed))

    def test_report_table_and_view_bin_order(self):
        report = analysis.build_report(self.data, self.manifest, json.dumps(self.archived).encode())
        headings = [line for line in report.splitlines() if line.startswith("## ")]
        self.assertEqual(headings, ["## View-count effects: HCC cohort",
                                    "## View-count effects: HCC cohort at ≤2.0 cm",
                                    "## View-count effects: hemangioma cohort",
                                    "## Cohort and view counts"])
        self.assertNotIn("| Combined |", report)
        counts_section = report.split("## Cohort and view counts\n", 1)[1]
        cohorts = [line.split("|")[1].strip() for line in counts_section.splitlines()
                   if line.startswith("| ")][1:]
        self.assertEqual(cohorts, ["HCC", "Hemangioma"])
        for section in report.split("## View-count effects: ")[1:]:
            labels = [line.split("|")[1].strip() for line in section.splitlines()
                      if line.startswith(("| 1 |", "| 2 |", "| 3 |", "| 4 |", "| 5 |", "| 6+ |"))]
            expected = ["1", "2", "3", "4", "5"] if section.startswith("HCC cohort at ≤2.0 cm") else [
                "6+", "5", "4", "3", "2", "1"]
            self.assertEqual(labels, expected)
        self.assertNotIn("| 3–5 |", report)

    def test_report_title_labels_and_paragraphs(self):
        report = analysis.build_report(self.data, self.manifest, json.dumps(self.archived).encode())
        self.assertTrue(report.startswith("# External-validation patient presence-based detection rates\n"))
        self.assertEqual(report.count(
            "| images per patient | patients | images | any-image rate | all-image rate |"), 3)
        for label in analysis.MODELS.values():
            self.assertNotIn(f"| {label} |", report)
        for section in report.split("## View-count effects: ")[1:]:
            table = section.split("## Cohort and view counts", 1)[0]
            for line in table.splitlines():
                if line.startswith("|"):
                    self.assertEqual(len(line.split("|")), 9)
        self.assertNotIn("| Data efficiency |", report)
        self.assertEqual(analysis.external.MODELS["data_efficiency"], "nnU-Net default augmentation")
        self.assertNotIn("For each patient, n is", report)
        self.assertIn(
            "All tables use nnU-Net default augmentation (experiment02 data efficiency), "
            "588-image AUL training pool, final checkpoints, seed 42, 150 epochs. "
            "Rates are mean ± sample SD across folds 0–4.\n\n"
            "Patients are joined by manifest case ID; every model/fold is checked against the full "
            "Clean cohort. Hem_87 is included.\n\n", report)
        self.assertTrue(report.endswith(
            "\n\nAll cases are mass-positive; flags do not confirm lesion localization or cancer, and "
            "specificity is not estimable. More views give any-image detection more opportunities "
            "and make all-image detection harder; comparisons are descriptive, not longitudinal. "
            "HCC size is the patient-table maximum diameter; missing sizes are separate.\n"))

    def test_example_uses_manifest_names_and_fold_specific_flags(self):
        for entry in self.entries[1:3]:
            entry["patient"] = "HCC_1146"
        raw = json.dumps(self.archived).encode()
        report = analysis.build_example_report(self.data, self.manifest, raw)
        for entry in self.entries[1:3]:
            self.assertIn(f"| `{entry['case']}` | "
                          f"`{entry['source_relative_path']}` |", report)
        self.assertIn("| mean GT diameter (cm) | mean predicted diameter | folds (0-4) |", report)
        self.assertNotIn("original filename", report)
        self.assertIn("| 0.90 | 6.8px (~0.1cm) | 1 0 1 0 1 |", report)
        self.assertIn("| 0.90 | 4.5px (~0.1cm) | 0 1 0 1 0 |", report)
        self.assertIn("| 1 0 1 0 1 | 75.0% |", report)
        self.assertIn("| 0 1 0 1 0 | 0.0% |", report)
        self.assertIn("\n\nParenthetical values are estimated physical diameters of the predictions, "
                      "using an assumed scale of 0.013 cm/px.\n\nSpatial agreement", report)
        for fold in analysis.FOLDS:
            self.assertIn(f"| {fold} | 1 | 1 | 2 |", report)
        self.assertIn(hashlib.sha256(raw).hexdigest(), report)
        self.assertIn(analysis.DATASET_ROOT.as_posix(), report)
        self.assertIn("snapshot `test`", report)
        self.assertIn("nonchronological", report)
        self.assertIn("not verified lesion localization", report)
        for field, value in (("snapshot_id", "stale"), ("schema_version", -1)):
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                analysis.build_example_report(self.data, {**self.manifest, field: value}, raw)

    def test_example_rejects_missing_patient(self):
        with self.assertRaisesRegex(RuntimeError, "HCC_1146 is missing"):
            analysis.build_example_report(self.data, self.manifest, json.dumps(self.archived).encode())

    def test_example_keeps_static_audit_separate_from_dynamic_clean_cohort(self):
        for entry in self.entries[1:3]:
            entry["patient"] = "HCC_1146"
        report = analysis.build_example_report(
            self.data, self.manifest, json.dumps(self.archived).encode())
        self.assertIn("SMC-LUD Clean: 2 images", report)
        metadata = report.split("## Verified source metadata\n", 1)[1].split(
            "## Per-image presence flags", 1)[0]
        for text in ("Static local audit (25 October 2026)",
                     "not clinical fields loaded from the canonical prediction dataset",
                      "original_data/HCC/HCC_patient_table.csv", "`No=292`", "`Subject_id=1146`",
                      "decade-valued, not exact age", "Height `165`, Weight `59`",
                      "units are not independently documented", "`pT2`", "`pT1`",
                      "`1.2x0.8x0.7 cm`", "7 unique images (3 clean, 4 caliper)",
                      "1 train / 2 validation", "from the model folds"):
            with self.subTest(text=text):
                self.assertIn(text, metadata)
        self.assertNotIn("HCC_423", report)
        self.assertIn("durations were not recorded", report)
        self.assertIn("batch wall durations, not HCC_1146 or individual-image durations", report)
        self.assertIn("not inference timestamps", report)

    def test_manifest_integrity_is_validated(self):
        for field, value in (("schema_version", 2), ("subsets", ["clean", "caliper"]),
                             ("case_count", 11), ("patient_count", 3)):
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                analysis.index_manifest({**self.archived, field: value})
        duplicate = {**self.archived, "cases": self.entries + [copy.deepcopy(self.entries[0])],
                     "case_count": 13}
        with self.assertRaisesRegex(RuntimeError, "Duplicate archived case ID"):
            analysis.index_manifest(duplicate)
        for changes in ({"tumor_max_diameter_cm": 2.1}, {"tumor_max_diameter_cm": None}):
            archived = copy.deepcopy(self.archived)
            archived["cases"][2].update(changes)
            with self.subTest(changes=changes), self.assertRaisesRegex(RuntimeError, "Inconsistent patient"):
                analysis.index_manifest(archived)

    def test_full_manifest_is_required_even_if_all_groups_agree(self):
        missing = [row for row in self.rows if row.image_id != "opaque-image-0"]
        extra = copy.deepcopy(self.rows)
        for row in self.rows[::12]:
            extra.append(SimpleNamespace(**{**vars(row), "image_id": "unmapped"}))
        for rows in (missing, extra):
            with self.subTest(count=len(rows)), self.assertRaisesRegex(RuntimeError, "full clean manifest cohort"):
                analysis.patient_groups(rows, self.archived)

    def test_image_metadata_must_match_manifest_not_just_other_folds(self):
        for field, value in (("pathology", "benign"), ("image_height_px", 511), ("image_width_px", 511)):
            rows = copy.deepcopy(self.rows)
            for row in rows[::12]:
                setattr(row, field, value)
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, "image metadata mismatch"):
                analysis.patient_groups(rows, self.archived)

    def test_source_suffix_is_checked_in_every_model_and_fold(self):
        for index in range(0, len(self.rows), 12):
            rows = copy.deepcopy(self.rows)
            rows[index].original_data_path = "wrong" + self.entries[0]["source_relative_path"]
            with self.subTest(index=index), self.assertRaisesRegex(RuntimeError, "source suffix mismatch"):
                analysis.patient_groups(rows, self.archived)

    def test_snapshot_schema_and_exact_archived_byte_provenance(self):
        raw = json.dumps(self.archived).encode()
        for field, value in (("snapshot_id", "stale"), ("schema_version", analysis.SCHEMA_VERSION - 1)):
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                analysis.build_report(self.data, {**self.manifest, field: value}, raw)
        for archive_bytes in (raw, raw + b"\n"):
            report = analysis.build_report(self.data, self.manifest, archive_bytes)
            self.assertIn(hashlib.sha256(archive_bytes).hexdigest(), report)


class PatientChartTests(unittest.TestCase):
    def setUp(self):
        groups = {}
        for fold in analysis.FOLDS:
            patients = [
                analysis.PatientCounts(f"hcc-{views}", "malignant", None,
                                       n=views, k=int(fold % 2 == 0))
                for views in range(1, 7)
            ]
            patients.append(analysis.PatientCounts("extra-hcc", "malignant", None, n=2, k=2))
            patients.append(analysis.PatientCounts("benign", "benign", None, n=1, k=0))
            groups["data_efficiency", fold] = patients
        self.results = analysis.build_chart_results(groups)

    def test_chart_uses_hcc_any_image_fold_means_for_one_to_five_views(self):
        self.assertEqual([result["views"] for result in self.results], [1, 2, 3, 4, 5])
        self.assertEqual([result["patients"] for result in self.results], [1, 2, 1, 1, 1])
        for result, expected in zip(self.results, [0.6, 0.8, 0.6, 0.6, 0.6]):
            self.assertAlmostEqual(result["rate"], expected)

    def test_chart_writes_both_formats_without_six_plus_or_legend_note(self):
        with patch("matplotlib.figure.Figure.savefig", autospec=True) as savefig:
            analysis.write_chart(self.results)
        self.assertEqual([call.args[1] for call in savefig.call_args_list],
                         [analysis.CHART_PATH, analysis.PDF_PATH])
        figure = savefig.call_args_list[0].args[0]
        ax = figure.axes[0]
        self.assertEqual(list(ax.lines[0].get_xdata()), [1, 2, 3, 4, 5])
        self.assertEqual([label.get_text() for label in ax.get_xticklabels()],
                         ["1\n(1 patients)", "2\n(2 patients)", "3\n(1 patients)",
                          "4\n(1 patients)", "5\n(1 patients)"])
        self.assertEqual([text.get_text() for text in ax.texts],
                         ["0.600", "0.800", "0.600", "0.600", "0.600"])
        self.assertIsNone(ax.get_legend())


class SpatialAgreementTests(unittest.TestCase):
    def test_patient_weighting_coverage_and_quartiles(self):
        patients = [analysis.PatientCounts("a", "malignant", None, n=3),
                    analysis.PatientCounts("b", "malignant", None, n=1),
                    analysis.PatientCounts("c", "malignant", None, n=2)]
        agreements = {"a": [0.0, 1.0, None], "b": [1.0], "c": [None, None]}
        self.assertEqual(analysis.summarize_spatial_agreements(patients, agreements),
                         ("3/6 (50.0%) images; 2/3 patients", "75.0% [62.5%, 87.5%]"))
        self.assertEqual(analysis.summarize_spatial_agreements(patients[:1], agreements),
                         ("2/3 (66.7%) images; 1/1 patients", "50.0% [50.0%, 50.0%]"))
        self.assertEqual(analysis.summarize_spatial_agreements(patients[2:], agreements),
                         ("0/2 (0.0%) images; 0/1 patients", "NA"))
        self.assertEqual(analysis.summarize_spatial_agreements([], agreements), ("NA", "NA"))

    def test_cohort_scores_use_default_model_and_all_folds(self):
        rows = []
        for model in analysis.MODELS:
            for fold in analysis.FOLDS:
                for image, pathology in (("image", "malignant"), ("benign-image", "benign")):
                    flagged = fold in (0, 4)
                    rows.append(SimpleNamespace(
                        experiment_name=model, evaluation_split="external_clean",
                        configuration_id=f"{model}_{fold}", training_set_size=588,
                        seed=42, checkpoint="final", epoch=150, encoder="PlainConvUNet",
                        fold=fold, image_id=image, pathology=pathology,
                        mass_present=True, evaluation_unit="image",
                        image_height_px=512, image_width_px=640,
                        triage_detection_flag=flagged, retained_component_count=int(flagged),
                        predicted_mass_area_retained_px=100 * int(flagged),
                        mean_pairwise_positive_fold_retained_mask_iou=(
                            0.25 if model == "data_efficiency" else 0.9),
                    ))
        with patch.object(analysis, "spatial_agreement_score",
                          wraps=analysis.spatial_agreement_score) as score:
            result = analysis.patient_spatial_agreements(
                rows, {"cases": [{"case": "image", "patient": "patient"},
                                 {"case": "benign-image", "patient": "benign-patient"}]})
        self.assertEqual(result, {"patient": [0.25], "benign-patient": [0.25]})
        self.assertEqual(score.call_count, 2)
        for call in score.call_args_list:
            selected = call.args[0]
            self.assertEqual([row.fold for row in selected], list(analysis.FOLDS))
            self.assertTrue(all(row.experiment_name == "data_efficiency" for row in selected))

    def agreement_rows(self, scores, flags):
        return [SimpleNamespace(
            image_id="example", fold=fold, triage_detection_flag=flag,
            mean_pairwise_positive_fold_retained_mask_iou=score,
        ) for fold, (score, flag) in enumerate(zip(scores, flags))]

    def test_common_canonical_score_includes_unflagged_folds_and_zero(self):
        for score, expected in ((0.0, "0.0%"), (0.25, "25.0%"), (1.0, "100.0%")):
            rows = self.agreement_rows([score] * 5, [True, False, False, False, True])
            with self.subTest(score=score):
                self.assertEqual(analysis.spatial_agreement_score(rows), score)
                self.assertEqual(analysis.spatial_agreement(rows), expected)

    def test_canonical_values_must_agree_across_all_folds(self):
        for different in (None, 0.5):
            rows = self.agreement_rows([0.25, different, 0.25], [True, False, True])
            with self.subTest(different=different), self.assertRaisesRegex(RuntimeError, "inconsistent"):
                analysis.spatial_agreement_score(rows)

    def test_null_exactly_when_fewer_than_two_positive_folds(self):
        for flags in ([False] * 5, [True, False, False, False, False]):
            with self.subTest(flags=flags):
                self.assertIsNone(analysis.spatial_agreement_score(self.agreement_rows([None] * 5, flags)))
                self.assertEqual(analysis.spatial_agreement(self.agreement_rows([None] * 5, flags)), "N/A")
                with self.assertRaisesRegex(RuntimeError, "eligibility"):
                    analysis.spatial_agreement_score(self.agreement_rows([0.0] * 5, flags))
        with self.assertRaisesRegex(RuntimeError, "eligibility"):
            analysis.spatial_agreement_score(self.agreement_rows([None] * 5, [True] * 5))

    def test_canonical_score_must_be_finite_and_in_unit_interval(self):
        for score in (-0.01, 1.01, float("inf"), -float("inf"), float("nan")):
            with self.subTest(score=score), self.assertRaises(RuntimeError):
                analysis.spatial_agreement_score(self.agreement_rows([score] * 5, [True] * 5))

    def test_empty_fold_rows_are_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "without fold rows"):
            analysis.spatial_agreement_score([])


class CurrentDetectionRatesByPatientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = analysis.load_predictions_dataset()
        cls.manifest = json.loads(analysis.MANIFEST_PATH.read_text())
        cls.raw = analysis.ARCHIVED_MANIFEST_PATH.read_bytes()
        cls.groups = analysis.patient_groups(cls.data.rows, json.loads(cls.raw))
        cls.report = analysis.build_report(cls.data, cls.manifest, cls.raw)

    def test_current_report_matches_inputs(self):
        self.assertEqual(analysis.OUTPUT_PATH.read_text(),
                         self.report)
        self.assertIn("patient-weighted presence-based detection averaged 92.34%", self.report)

    def test_current_chart_matches_original_one_to_five_view_values(self):
        results = analysis.build_chart_results(self.groups)
        self.assertEqual([result["patients"] for result in results], [129, 99, 67, 43, 29])
        self.assertEqual([f"{result['rate']:.3f}" for result in results],
                         ["0.916", "0.988", "0.988", "1.000", "1.000"])

    def test_current_example_matches_all_patient_images_and_totals(self):
        report = analysis.build_example_report(self.data, self.manifest, self.raw)
        self.assertEqual(analysis.EXAMPLE_OUTPUT_PATH.read_text(), report)
        entries = [entry for entry in json.loads(self.raw)["cases"]
                   if entry["patient"] == "HCC_1146"]
        self.assertEqual(len(entries), 3)
        for cell in ("114.6px (~1.5cm)", "0.0px (~0.0cm)", "19.9px (~0.3cm)"):
            self.assertIn(cell, report)
        groups = analysis.select_groups(self.data.rows)
        for entry in entries:
            flags = [next(row.triage_detection_flag for row in groups["data_efficiency", fold]
                          if row.image_id == entry["case"]) for fold in analysis.FOLDS]
            self.assertIn(f"| `{entry['case']}` | "
                          f"`{entry['source_relative_path']}` | 0.90 | ", report)
            self.assertIn(" | " + " ".join(str(int(flag)) for flag in flags) + " |", report)
        for fold in analysis.FOLDS:
            patient = next(patient for patient in self.groups["data_efficiency", fold]
                           if patient.patient == "HCC_1146")
            self.assertIn(f"| {fold} | {patient.k} | {patient.n - patient.k} | {patient.n} |", report)

    def test_example_flags_match_original_results_and_prediction_paths(self):
        import csv

        original_path = analysis.PROJECT_ROOT / "archives/06_external_validation/clean/logs/per_image_results.csv"
        with original_path.open() as stream:
            original = {(int(row["fold"]), row["case"]): row["triage_detection_flag"] == "True"
                        for row in csv.DictReader(stream)
                        if row["patient"] == "HCC_1146" and row["experiment_name"] == "data_efficiency"}
        expected = {"0e8bba85": [1, 1, 1, 1, 1], "10b944a1": [0, 0, 0, 0, 0],
                    "a0d5a81f": [0, 0, 1, 1, 0]}
        groups = analysis.select_groups(self.data.rows)
        self.assertEqual(len(original), 15)
        for fold in analysis.FOLDS:
            for row in groups["data_efficiency", fold]:
                if (fold, row.image_id) not in original:
                    continue
                self.assertEqual(row.triage_detection_flag, original[fold, row.image_id])
                self.assertEqual(row.triage_detection_flag, bool(expected[row.image_id.rsplit("_", 1)[1]][fold]))
                self.assertIn(f"data_efficiency_588images_seed42_fold{fold}_final/", row.prediction_path)
                self.assertTrue((analysis.PROJECT_ROOT / row.prediction_path).is_file())

    def test_example_clinical_audit_matches_source_csv_and_reference(self):
        import csv

        path = analysis.PROJECT_ROOT / analysis.DATASET_ROOT / "original_data/HCC/HCC_patient_table.csv"
        with path.open() as stream:
            patient = next(row for row in csv.DictReader(stream) if row["Subject_id"] == "1146")
        self.assertEqual([patient[field] for field in
                          ("No", "age", "Height", "Weight", "Sex", "Tumor size", "Max_Diameter")],
                         ["292", "80", "165", "59", "1", "1.2x0.8x0.7 cm", "1.2"])
        self.assertEqual(patient["Pathologic T stage (modified UICC, 2000)"], "pT2")
        self.assertEqual(patient["Pathologic T stage (AJCC, 2010)"], "pT1")
        reference_path = analysis.PROJECT_ROOT / "experiments/06_external_validation/reference/smc_lud_reference.json"
        images = [entry for entry in json.loads(reference_path.read_text())["images"]
                  if entry["patient"] == "HCC_1146"]
        self.assertEqual(len(images), 7)
        self.assertEqual(sum(entry["subset"] == "clean" for entry in images), 3)
        self.assertEqual(sum(entry["split"] == "train" for entry in images), 5)
        self.assertEqual(sum(entry["split"] == "test" for entry in images), 2)
        self.assertEqual(sum(entry["clean_split"] == "val" for entry in images), 2)
        for entry in images:
            self.assertEqual((entry["height"], entry["width"], entry["tumor_max_diameter_cm"]),
                             (512, 512, 1.2))

    def test_example_batch_timing_is_supported_by_original_log(self):
        log_path = analysis.PROJECT_ROOT / "archives/06_external_validation/clean/logs/runner.log"
        lines = log_path.read_text().splitlines()
        report = analysis.build_example_report(self.data, self.manifest, self.raw)
        start = 0
        for fold, (line_number, seconds) in enumerate(
                [(13303, "281.9"), (26607, "281.5"), (39911, "279.1"),
                 (53215, "280.6"), (66519, "278.4")]):
            batch = lines[start:line_number]
            self.assertEqual(batch[0], f"Predicting data_efficiency_588images_seed42_fold{fold}_final...")
            self.assertEqual(batch[-1], f"  {seconds}s")
            self.assertIn(f"fold {fold} {seconds} s", report)
            self.assertIn("overwrite was set to False, so I am only working on cases that haven't been predicted yet. That's 2656 cases.", batch)
            for suffix in ("0e8bba85", "10b944a1", "a0d5a81f"):
                self.assertIn(f"Predicting smc_HCC_1146_{suffix}:", batch)
                self.assertIn(f"done with smc_HCC_1146_{suffix}", batch)
            start = line_number + 1

    def test_view_tables_partition_each_cohort(self):
        report = self.report
        sections = report.split("## View-count effects: ")[1:]
        for section, (patients, images) in zip(
                (sections[0], sections[2]), ((421, 1389), (323, 1267))):
            rows = [line.split("|") for line in section.splitlines()
                    if line.startswith(("| 1 |", "| 2 |", "| 3 |", "| 4 |", "| 5 |", "| 6+ |"))]
            self.assertEqual(len(rows), 6)
            self.assertEqual(sum(int(row[2]) for row in rows), patients)
            self.assertEqual(sum(int(row[3]) for row in rows), images)
            expected_counts = [(29, 145), (43, 172), (67, 201)] if patients == 421 else [
                (21, 105), (21, 84), (34, 102)]
            self.assertEqual([(int(row[2]), int(row[3])) for row in rows[1:4]], expected_counts)

    def test_small_hcc_table_has_only_observed_one_to_five_view_rows(self):
        section = self.report.split("## View-count effects: HCC cohort at ≤2.0 cm\n", 1)[1].split("## ", 1)[0]
        rows = [line.split("|") for line in section.splitlines()
                if line.startswith(("| 1 |", "| 2 |", "| 3 |", "| 4 |", "| 5 |"))]
        self.assertEqual([(int(row[1]), int(row[2]), int(row[3])) for row in rows],
                         [(1, 26, 26), (2, 21, 42), (3, 14, 42), (4, 8, 32), (5, 9, 45)])
        self.assertNotIn("| 6+ |", section)
        self.assertNotIn("projected", section.lower())
        for row in rows:
            views = int(row[1])
            summaries = [analysis.summarize([
                patient for patient in analysis.cohort_patients(self.groups["data_efficiency", fold], "HCC<=2cm")
                if patient.n == views]) for fold in analysis.FOLDS]
            for column, metric in ((4, "any_image_rate"), (5, "all_image_rate")):
                self.assertEqual(row[column].strip(), analysis.mean_sd(
                    [summary[metric] for summary in summaries], 3))

    def test_current_counts_views_and_baseline_rates(self):
        expected = {"all": (744, 2656), "HCC": (421, 1389), "hemangioma": (323, 1267),
                    "HCC<2cm": (85, 316), "HCC>=2cm": (319, 1009), "HCCmissingSize": (17, 64)}
        self.assertEqual(len(self.groups), 15)
        for key, patients in self.groups.items():
            for cohort, counts in expected.items():
                subset = analysis.cohort_patients(patients, cohort)
                with self.subTest(group=key, cohort=cohort):
                    self.assertEqual((len(subset), sum(patient.n for patient in subset)), counts)
        patients = self.groups["data_efficiency", 0]
        views = [patient.n for patient in patients]
        self.assertEqual((statistics.median(views), min(views), max(views), views.count(1)), (2, 1, 46, 240))
        result = analysis.summarize(patients)
        self.assertEqual(result["flagged_images"], 2426)
        self.assertAlmostEqual(result["patient_weighted_fraction"], 0.928097, places=6)
        self.assertEqual((result["any_image_rate"], result["all_image_rate"]), (721 / 744, 622 / 744))
        small = analysis.summarize(analysis.cohort_patients(patients, "HCC<2cm"))
        self.assertEqual(small["flagged_images"], 269)
        self.assertAlmostEqual(small["patient_weighted_fraction"], 0.912825, places=6)


if __name__ == "__main__":
    unittest.main()
