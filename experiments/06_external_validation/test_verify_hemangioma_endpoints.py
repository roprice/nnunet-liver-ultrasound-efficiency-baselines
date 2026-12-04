import importlib
import unittest

tool = importlib.import_module("experiments.06_external_validation.verify_hemangioma_endpoints")


def pairs(n):
    return [{"clean_case": f"c{i}", "caliper_case": f"k{i}", "patient": f"P{i // 2}"} for i in range(n)]


class SelectQueueTests(unittest.TestCase):
    def test_seeded_sample_excludes_outliers_and_appends_them(self):
        queue = tool.select_queue(pairs(50), sample_size=10, seed=1, outliers=("c3", "c7"))
        self.assertEqual(queue, tool.select_queue(pairs(50), sample_size=10, seed=1, outliers=("c3", "c7")))
        random_cases = [item["clean_case"] for item in queue if item["group"] == "random"]
        self.assertEqual(len(random_cases), 10)
        self.assertEqual(len(set(random_cases)), 10)
        self.assertNotIn("c3", random_cases)
        self.assertEqual(sorted(item["clean_case"] for item in queue if item["group"] == "outlier"),
                         ["c3", "c7"])

    def test_unknown_outlier_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "no twin"):
            tool.select_queue(pairs(5), sample_size=2, outliers=("missing",))


class CompareTests(unittest.TestCase):
    def test_errors_use_the_better_point_assignment(self):
        result = tool.compare([[0, 103], [0, 0]], [[0, 0], [0, 100]])
        self.assertEqual(result["max_endpoint_error_px"], 3)
        self.assertAlmostEqual(result["max_endpoint_error_fraction"], 0.03)
        self.assertAlmostEqual(result["diameter_ratio"], 1.03)
        self.assertAlmostEqual(result["center_offset_px"], 1.5)

    def test_identical_circles_have_iou_one(self):
        points = [[20, 10], [20, 40]]
        self.assertEqual(tool.circle_iou(points, points, 50, 60), 1.0)
        self.assertLess(tool.circle_iou(points, [[20, 30], [20, 50]], 50, 60), 0.5)


if __name__ == "__main__":
    unittest.main()
