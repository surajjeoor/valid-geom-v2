"""
Self-Intersection Detector

Detects linestrings whose segments cross each other. In a valid street
network, a single road line should not cross itself. Self-intersections
typically arise from coordinate errors during generalization or editing.

Uses a segment-pair intersection test based on the cross-product method.
"""

import numpy as np
from typing import List, Optional, Tuple
from parsers.wkt_parser import Geometry
from validators.base_validator import BaseValidator, ValidationFinding
import config


def _cross_2d(v: np.ndarray, w: np.ndarray) -> float:
    """2D cross product of vectors v and w."""
    return v[0] * w[1] - v[1] * w[0]


def _segments_intersect(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray
) -> Optional[Tuple[float, float]]:
    """
    Check if segment (p1->p2) intersects segment (p3->p4).
    Returns the intersection point (x, y) or None.
    Does not flag touching at shared endpoints.
    """
    d1 = p2 - p1
    d2 = p4 - p3
    cross = _cross_2d(d1, d2)

    if abs(cross) < 1e-12:
        return None  # Parallel or collinear

    t = _cross_2d(p3 - p1, d2) / cross
    u = _cross_2d(p3 - p1, d1) / cross

    # Strict interior intersection (exclude endpoints to avoid false positives
    # at legitimate vertex connections)
    eps = 1e-9
    if eps < t < (1 - eps) and eps < u < (1 - eps):
        ix = p1[0] + t * d1[0]
        iy = p1[1] + t * d1[1]
        return (float(ix), float(iy))

    return None


class SelfIntersectionDetector(BaseValidator):
    """Detect self-intersecting linestrings."""

    name = "self_intersection_detector"
    description = "Detects linestrings that cross themselves"

    def validate(self, geometries: List[Geometry]) -> List[ValidationFinding]:
        findings = []

        for geom in geometries:
            n_segs = geom.num_vertices - 1
            if n_segs < 2:
                continue

            intersection_points = []

            for i in range(n_segs):
                for j in range(i + 2, n_segs):
                    # Skip adjacent segments (they share a vertex)
                    if j == i + 1:
                        continue

                    pt = _segments_intersect(
                        geom.coords[i],
                        geom.coords[i + 1],
                        geom.coords[j],
                        geom.coords[j + 1],
                    )
                    if pt is not None:
                        intersection_points.append(
                            {"x": pt[0], "y": pt[1], "seg_a": i, "seg_b": j}
                        )

            if intersection_points:
                # Use first intersection as the location
                loc = (intersection_points[0]["x"], intersection_points[0]["y"])
                findings.append(
                    ValidationFinding(
                        error_type="self_intersection",
                        severity=config.SEVERITY["self_intersection"],
                        geometry_ids=[geom.id],
                        location=loc,
                        description=(
                            f"Geometry {geom.id} has {len(intersection_points)} "
                            f"self-intersection(s)"
                        ),
                        details={
                            "num_intersections": len(intersection_points),
                            "intersections": intersection_points,
                        },
                    )
                )

        return findings
