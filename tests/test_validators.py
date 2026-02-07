"""
Unit tests for the geometry QA validators.

Run with: python -m pytest tests/ -v
Or:       python tests/test_validators.py
"""

import sys
import os
import numpy as np

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from parsers.wkt_parser import Geometry, parse_wkt_string
from validators.gap_detector import GapDetector
from validators.short_segment import ShortSegmentDetector
from validators.duplicate_detector import DuplicateDetector
from validators.self_intersection import SelfIntersectionDetector
from validators.dangling_node import DanglingNodeDetector


def _make_geom(geom_id, coords):
    """Helper to create a Geometry from a list of (x, y) tuples."""
    return Geometry(geom_id, np.array(coords, dtype=np.float64))


class TestGapDetector:
    """Tests for near-miss gap detection."""

    def test_no_gap_when_coincident(self):
        """Coincident endpoints should NOT be flagged."""
        g1 = _make_geom(0, [(0, 0), (10, 0)])
        g2 = _make_geom(1, [(10, 0), (20, 0)])
        detector = GapDetector(gap_tolerance=2.0, snap_tolerance=0.01)
        findings = detector.validate([g1, g2])
        assert len(findings) == 0, "Coincident endpoints should not be flagged"

    def test_gap_detected(self):
        """Endpoints separated by a small gap should be flagged."""
        g1 = _make_geom(0, [(0, 0), (10, 0)])
        g2 = _make_geom(1, [(10.5, 0), (20, 0)])  # 0.5 unit gap
        detector = GapDetector(gap_tolerance=2.0, snap_tolerance=0.01)
        findings = detector.validate([g1, g2])
        assert len(findings) >= 1, "Should detect the 0.5-unit gap"
        assert findings[0].error_type == "gap"

    def test_no_gap_when_too_far(self):
        """Endpoints far apart should NOT be flagged."""
        g1 = _make_geom(0, [(0, 0), (10, 0)])
        g2 = _make_geom(1, [(50, 50), (60, 50)])
        detector = GapDetector(gap_tolerance=2.0, snap_tolerance=0.01)
        findings = detector.validate([g1, g2])
        assert len(findings) == 0, "Distant endpoints should not be flagged"


class TestShortSegmentDetector:
    """Tests for micro-segment detection."""

    def test_short_segment_detected(self):
        g = _make_geom(0, [(0, 0), (0.1, 0.1)])
        detector = ShortSegmentDetector(min_length=0.5)
        findings = detector.validate([g])
        assert len(findings) == 1
        assert findings[0].error_type == "short_segment"

    def test_normal_segment_not_flagged(self):
        g = _make_geom(0, [(0, 0), (10, 10)])
        detector = ShortSegmentDetector(min_length=0.5)
        findings = detector.validate([g])
        assert len(findings) == 0


class TestDuplicateDetector:
    """Tests for duplicate geometry detection."""

    def test_exact_duplicate(self):
        g1 = _make_geom(0, [(0, 0), (5, 5), (10, 0)])
        g2 = _make_geom(1, [(0, 0), (5, 5), (10, 0)])
        detector = DuplicateDetector(tolerance=0.1)
        findings = detector.validate([g1, g2])
        assert len(findings) == 1
        assert findings[0].error_type == "duplicate"

    def test_near_duplicate(self):
        g1 = _make_geom(0, [(0, 0), (5, 5), (10, 0)])
        g2 = _make_geom(1, [(0.01, 0.01), (5.01, 5.01), (10.01, 0.01)])
        detector = DuplicateDetector(tolerance=0.1)
        findings = detector.validate([g1, g2])
        assert len(findings) == 1

    def test_different_geometries(self):
        g1 = _make_geom(0, [(0, 0), (5, 5), (10, 0)])
        g2 = _make_geom(1, [(100, 100), (105, 105), (110, 100)])
        detector = DuplicateDetector(tolerance=0.1)
        findings = detector.validate([g1, g2])
        assert len(findings) == 0


class TestSelfIntersectionDetector:
    """Tests for self-intersection detection."""

    def test_figure_eight_detected(self):
        """A figure-8 shape should have a self-intersection."""
        g = _make_geom(0, [(0, 0), (10, 10), (10, 0), (0, 10)])
        detector = SelfIntersectionDetector()
        findings = detector.validate([g])
        assert len(findings) == 1
        assert findings[0].error_type == "self_intersection"

    def test_straight_line_ok(self):
        g = _make_geom(0, [(0, 0), (5, 0), (10, 0)])
        detector = SelfIntersectionDetector()
        findings = detector.validate([g])
        assert len(findings) == 0


class TestDanglingNodeDetector:
    """Tests for dangling node detection."""

    def test_connected_network(self):
        """Fully connected T-junction should have no dangling endpoints at junction."""
        g1 = _make_geom(0, [(0, 0), (10, 0)])
        g2 = _make_geom(1, [(10, 0), (20, 0)])
        g3 = _make_geom(2, [(10, 0), (10, 10)])
        detector = DanglingNodeDetector(min_valence=2)
        findings = detector.validate([g1, g2, g3])
        # The junction at (10,0) has valence 3, but the loose ends at
        # (0,0), (20,0), and (10,10) are all valence 1 (dangling)
        dangling_locations = set(f.location for f in findings)
        # (10,0) should NOT be in findings
        assert (10.0, 0.0) not in dangling_locations

    def test_isolated_line_has_dangling(self):
        """A single isolated line should have 2 dangling endpoints."""
        g = _make_geom(0, [(0, 0), (10, 10)])
        detector = DanglingNodeDetector(min_valence=2)
        findings = detector.validate([g])
        assert len(findings) == 2


class TestWKTParser:
    """Tests for WKT parsing."""

    def test_parse_simple_linestring(self):
        wkt = "LINESTRING(0 0, 5 5, 10 0)"
        geom = parse_wkt_string(wkt)
        assert geom is not None
        assert geom.num_vertices == 3
        assert np.allclose(geom.coords[0], [0, 0])
        assert np.allclose(geom.coords[-1], [10, 0])

    def test_geometry_length(self):
        geom = _make_geom(0, [(0, 0), (3, 4)])
        assert abs(geom.length - 5.0) < 1e-10

    def test_sinuosity(self):
        # A straight line has sinuosity 1.0
        geom = _make_geom(0, [(0, 0), (5, 0), (10, 0)])
        assert abs(geom.sinuosity - 1.0) < 1e-10


def run_all_tests():
    """Run all tests and print results."""
    test_classes = [
        TestWKTParser,
        TestGapDetector,
        TestShortSegmentDetector,
        TestDuplicateDetector,
        TestSelfIntersectionDetector,
        TestDanglingNodeDetector,
    ]

    total = 0
    passed = 0
    failed = 0
    errors = []

    for cls in test_classes:
        instance = cls()
        test_methods = [m for m in dir(instance) if m.startswith("test_")]
        for method_name in test_methods:
            total += 1
            full_name = f"{cls.__name__}.{method_name}"
            try:
                getattr(instance, method_name)()
                passed += 1
                print(f"  ✅ {full_name}")
            except AssertionError as e:
                failed += 1
                errors.append((full_name, str(e)))
                print(f"  ❌ {full_name}: {e}")
            except Exception as e:
                failed += 1
                errors.append((full_name, str(e)))
                print(f"  💥 {full_name}: {e}")

    print(f"\n{'='*50}")
    print(f"Results: {passed}/{total} passed, {failed} failed")
    if errors:
        print("\nFailed tests:")
        for name, msg in errors:
            print(f"  - {name}: {msg}")
    return failed == 0


if __name__ == "__main__":
    print("Running Geometry QA Tests...\n")
    success = run_all_tests()
    sys.exit(0 if success else 1)
