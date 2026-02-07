"""
test_validator.py - Unit tests for the Geometry QA system.

Tests each validation rule against known good and bad geometries.
Run with: python -m pytest tests/ -v
Or:       python tests/test_validator.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
from src.wkt_parser import parse_wkt_file, _parse_linestring
from src.geometry_utils import (
    distance, segment_length, self_intersects, compute_angles,
    find_dangling_nodes, point_to_segment_distance,
)
from src.rule_validator import GeometryValidator
from src.anomaly_detector import GeometryAnomalyDetector, extract_features


class TestWKTParser(unittest.TestCase):
    """Tests for the WKT parser."""

    def test_parse_simple_linestring(self):
        wkt = "LINESTRING(0 0, 1 1, 2 0)"
        result = _parse_linestring(wkt)
        self.assertEqual(len(result), 3)
        self.assertAlmostEqual(result[0][0], 0.0)
        self.assertAlmostEqual(result[1][1], 1.0)

    def test_parse_empty(self):
        result = _parse_linestring("NOT_A_LINESTRING")
        self.assertEqual(result, [])

    def test_parse_file(self):
        data_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "streets_xgen.wkt"
        )
        if os.path.exists(data_path):
            geoms = parse_wkt_file(data_path)
            self.assertGreater(len(geoms), 0)
            for g in geoms:
                self.assertGreaterEqual(len(g), 2)


class TestGeometryUtils(unittest.TestCase):
    """Tests for geometry utility functions."""

    def test_distance(self):
        self.assertAlmostEqual(distance((0, 0), (3, 4)), 5.0)
        self.assertAlmostEqual(distance((1, 1), (1, 1)), 0.0)

    def test_segment_length(self):
        line = [(0, 0), (3, 0), (3, 4)]
        self.assertAlmostEqual(segment_length(line), 7.0)

    def test_self_intersects_clean(self):
        line = [(0, 0), (1, 0), (2, 0), (3, 0)]
        self.assertEqual(self_intersects(line), [])

    def test_self_intersects_bowtie(self):
        # Bowtie: segments 0-1 and 2-3 cross
        bowtie = [(0, 0), (10, 10), (10, 0), (0, 10)]
        crossings = self_intersects(bowtie)
        self.assertGreater(len(crossings), 0)

    def test_compute_angles_straight(self):
        line = [(0, 0), (1, 0), (2, 0)]
        angles = compute_angles(line)
        self.assertAlmostEqual(angles[0], 180.0, places=1)

    def test_compute_angles_right_turn(self):
        line = [(0, 0), (1, 0), (1, 1)]
        angles = compute_angles(line)
        self.assertAlmostEqual(angles[0], 90.0, places=1)

    def test_point_to_segment_distance(self):
        d = point_to_segment_distance((1, 1), (0, 0), (2, 0))
        self.assertAlmostEqual(d, 1.0)


class TestRuleValidator(unittest.TestCase):
    """Tests for rule-based validation."""

    def setUp(self):
        self.validator = GeometryValidator(config={
            "gap_threshold": 2.0,
            "snap_tolerance": 1e-4,
            "min_segment_length": 0.5,
            "min_angle": 15.0,
            "coord_bounds": (0, 0, 100, 100),
            "duplicate_tolerance": 0.01,
        })

    def test_detects_short_segment(self):
        geoms = [
            [(10, 10), (50, 50)],         # normal
            [(20, 20), (20.1, 20.05)],     # very short
        ]
        report = self.validator.validate(geoms)
        short_errors = [e for e in report.errors if e.rule_name == "short_segment"]
        self.assertGreater(len(short_errors), 0)

    def test_detects_duplicate(self):
        geom = [(10, 10), (20, 20), (30, 30)]
        geoms = [geom, list(geom)]  # exact duplicate
        report = self.validator.validate(geoms)
        dup_errors = [e for e in report.errors if e.rule_name == "duplicate_geometry"]
        self.assertGreater(len(dup_errors), 0)

    def test_detects_self_intersection(self):
        bowtie = [(0, 0), (10, 10), (10, 0), (0, 10), (0, 0)]
        geoms = [bowtie]
        report = self.validator.validate(geoms)
        si_errors = [e for e in report.errors
                     if e.rule_name == "self_intersection"]
        self.assertGreater(len(si_errors), 0)

    def test_detects_coord_out_of_range(self):
        geoms = [[(10, 10), (500, 500)]]  # 500 > bounds max 100
        report = self.validator.validate(geoms)
        oor_errors = [e for e in report.errors
                      if e.rule_name == "coordinate_out_of_range"]
        self.assertGreater(len(oor_errors), 0)

    def test_clean_data_minimal_errors(self):
        geoms = [
            [(10, 10), (20, 15), (30, 10)],
            [(30, 10), (40, 20), (50, 10)],
        ]
        report = self.validator.validate(geoms)
        critical = [e for e in report.errors if e.severity == "critical"]
        # Clean connected data should have no critical errors
        # (dangling nodes are warnings, not critical)
        self.assertEqual(len(critical), 0)


class TestAnomalyDetector(unittest.TestCase):
    """Tests for ML anomaly detection."""

    def test_feature_extraction(self):
        geom = [(0, 0), (10, 0), (10, 10)]
        features = extract_features(geom)
        self.assertIn("length", features)
        self.assertIn("sinuosity", features)
        self.assertGreater(features["length"], 0)

    def test_train_and_predict(self):
        # Create a batch of similar geometries + one outlier
        geoms = []
        for i in range(20):
            geoms.append([(0, i * 10), (50, i * 10 + 5), (100, i * 10)])

        # Add an outlier: extremely short and spiky
        geoms.append([(0, 0), (0.01, 0.01)])

        detector = GeometryAnomalyDetector(contamination=0.1)
        results = detector.train_and_predict(geoms)

        self.assertEqual(len(results), len(geoms))
        anomalies = [r for r in results if r["is_anomaly"]]
        self.assertGreater(len(anomalies), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
