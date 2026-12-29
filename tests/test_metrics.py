"""Regression tests for GeoMosaic distance percentiles and success rates."""

import unittest

from geoexperts.distance import haversine_distance
from geoexperts.evaluation.metrics import _summarize, score


class DistanceMetricsTests(unittest.TestCase):
    def test_only_json_true_can_mark_a_coordinate_valid(self):
        target = {"latitude": 0, "longitude": 0, "geometry_kind": "point"}
        rows = [{"id": "sample", "task": "C", "target": target}]
        for flag in (True, False, "false", "true", 1, 0, None, [], {}):
            with self.subTest(flag=flag):
                pred = {"latitude": 0, "longitude": 0, "valid_coordinate": flag}
                summary = score(rows, {"sample": pred})["overall"]
                expected = 1.0 if flag is True else 0.0
                self.assertEqual(summary["valid_rate"], expected)
                self.assertEqual(summary["accuracy_by_km"]["1"], expected)
        self.assertEqual(score(rows, {"sample": target})["overall"]["valid_rate"], 1.0)

    def test_invalid_predictions_affect_percentiles_but_remain_misses(self):
        summary = _summarize([(1.0, True), (10.0, False), (None, False)])
        self.assertEqual(summary["median_km"], 10.0)
        self.assertEqual(summary["p90_km"], 10.0)
        self.assertEqual(summary["valid_rate"], 2 / 3)
        self.assertEqual(summary["accuracy_by_km"]["25"], 2 / 3)
        self.assertEqual(summary["compact_area_containment_rate"], 1 / 3)

    def test_percentiles_interpolate_after_filling_missing_errors(self):
        # Sorted errors are 1 through 11, followed by another 11.
        summary = _summarize([(d, None) for d in range(1, 12)] + [(None, None)])
        self.assertEqual(summary["median_km"], 6.5)
        self.assertAlmostEqual(summary["p90_km"], 10.9)

    def test_each_task_and_overall_use_their_own_maximum(self):
        target = {"latitude": 0, "longitude": 0, "geometry_kind": "point"}
        rows = [
            {"id": i, "task": task, "target": target}
            for i, task in enumerate(["N1", "N1", "N1", "N2", "N2"])
        ]
        predictions = {
            0: {"latitude": 0, "longitude": 1},
            1: {"latitude": 0, "longitude": 2},
            # ID 2 is missing.
            3: {"latitude": 0, "longitude": 5},
            4: {"latitude": 0, "longitude": 0, "valid_coordinate": False},
        }
        summary = score(rows, predictions)
        for group, lon in (("N1", 2), ("N2", 5), ("overall", 5)):
            expected = haversine_distance(0, lon, 0, 0)
            self.assertAlmostEqual(summary[group]["median_km"], expected)
            self.assertAlmostEqual(summary[group]["p90_km"], expected)

    def test_no_valid_error_is_distinct_from_zero_error(self):
        invalid = _summarize([(None, None), (None, None)])
        self.assertIsNone(invalid["median_km"])
        self.assertIsNone(invalid["p90_km"])
        mixed = _summarize([(0.0, None), (None, None)])
        self.assertEqual(mixed["median_km"], 0.0)
        self.assertEqual(mixed["p90_km"], 0.0)
        self.assertEqual(mixed["accuracy_by_km"]["1"], 0.5)
