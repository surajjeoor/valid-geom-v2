"""
Duplicate Geometry Detector

Detects linestrings that are near-duplicates of each other. This can happen
when data is imported from multiple sources or when editing introduces
accidental copies. Duplicate geometries cause rendering artifacts (double-drawn
roads) and corrupt topology.

Uses a simplified Hausdorff-like distance: the maximum of the minimum distances
from each vertex of one geometry to the closest vertex of another.
"""

import numpy as np
from typing import List
from parsers.wkt_parser import Geometry
from validators.base_validator import BaseValidator, ValidationFinding
import config


def _directed_hausdorff(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
    """
    Compute the directed Hausdorff distance from A to B.
    For each point in A, find the minimum distance to any point in B,
    then return the maximum of those minimums.
    """
    max_min_dist = 0.0
    for pt in coords_a:
        dists = np.sqrt(np.sum((coords_b - pt) ** 2, axis=1))
        min_dist = np.min(dists)
        if min_dist > max_min_dist:
            max_min_dist = min_dist
    return max_min_dist


def hausdorff_distance(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
    """Symmetric Hausdorff distance between two coordinate arrays."""
    return max(
        _directed_hausdorff(coords_a, coords_b),
        _directed_hausdorff(coords_b, coords_a),
    )


class DuplicateDetector(BaseValidator):
    """Detect near-duplicate geometries."""

    name = "duplicate_detector"
    description = "Detects near-duplicate linestrings"

    def __init__(self, tolerance: float = None):
        self.tolerance = tolerance or config.DUPLICATE_TOLERANCE

    def validate(self, geometries: List[Geometry]) -> List[ValidationFinding]:
        findings = []
        n = len(geometries)
        flagged_pairs = set()

        for i in range(n):
            for j in range(i + 1, n):
                gi, gj = geometries[i], geometries[j]

                # Quick reject: if bounding boxes don't overlap, skip
                bb_i = gi.bounding_box
                bb_j = gj.bounding_box
                if (
                    bb_i[2] < bb_j[0] - self.tolerance
                    or bb_j[2] < bb_i[0] - self.tolerance
                    or bb_i[3] < bb_j[1] - self.tolerance
                    or bb_j[3] < bb_i[1] - self.tolerance
                ):
                    continue

                # Quick reject: if lengths differ significantly, skip
                if abs(gi.length - gj.length) > self.tolerance * 10:
                    continue

                dist = hausdorff_distance(gi.coords, gj.coords)

                if dist <= self.tolerance:
                    pair_key = (min(gi.id, gj.id), max(gi.id, gj.id))
                    if pair_key not in flagged_pairs:
                        flagged_pairs.add(pair_key)
                        mid_x = float((gi.coords[:, 0].mean() + gj.coords[:, 0].mean()) / 2)
                        mid_y = float((gi.coords[:, 1].mean() + gj.coords[:, 1].mean()) / 2)
                        findings.append(
                            ValidationFinding(
                                error_type="duplicate",
                                severity=config.SEVERITY["duplicate"],
                                geometry_ids=[gi.id, gj.id],
                                location=(mid_x, mid_y),
                                description=(
                                    f"Near-duplicate geometries {gi.id} and {gj.id} "
                                    f"(Hausdorff distance={dist:.6f})"
                                ),
                                details={
                                    "hausdorff_distance": round(dist, 6),
                                    "length_a": round(gi.length, 4),
                                    "length_b": round(gj.length, 4),
                                },
                            )
                        )

        return findings
