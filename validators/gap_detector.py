"""
Gap / Near-Miss Detector

Detects pairs of line endpoints that are very close but not coincident,
indicating a potential connectivity gap in the street network.

In a properly connected network, streets meet at shared nodes. When
generalization or editing introduces small displacements, endpoints that
should be coincident become separated by a tiny gap. These near-miss
connections are a common source of topological errors.
"""

import numpy as np
from typing import List
from parsers.wkt_parser import Geometry
from validators.base_validator import BaseValidator, ValidationFinding
import config


class GapDetector(BaseValidator):
    """Detect near-miss gaps between line endpoints."""

    name = "gap_detector"
    description = "Detects near-miss gaps between line endpoints that should be connected"

    def __init__(self, gap_tolerance: float = None, snap_tolerance: float = None):
        self.gap_tolerance = gap_tolerance or config.GAP_TOLERANCE
        self.snap_tolerance = snap_tolerance or config.SNAP_TOLERANCE

    def validate(self, geometries: List[Geometry]) -> List[ValidationFinding]:
        findings = []

        # Collect all endpoints with their geometry ID and position (start/end)
        endpoints = []
        for geom in geometries:
            endpoints.append((geom.id, "start", geom.start_point))
            endpoints.append((geom.id, "end", geom.end_point))

        n = len(endpoints)

        # Brute-force pairwise check (fine for datasets of this size)
        for i in range(n):
            for j in range(i + 1, n):
                gid_i, pos_i, pt_i = endpoints[i]
                gid_j, pos_j, pt_j = endpoints[j]

                # Skip endpoints from the same geometry
                if gid_i == gid_j:
                    continue

                dist = np.linalg.norm(pt_i - pt_j)

                # Flag if close but NOT coincident
                if self.snap_tolerance < dist <= self.gap_tolerance:
                    midpoint = (pt_i + pt_j) / 2.0
                    findings.append(
                        ValidationFinding(
                            error_type="gap",
                            severity=config.SEVERITY["gap"],
                            geometry_ids=[gid_i, gid_j],
                            location=(float(midpoint[0]), float(midpoint[1])),
                            description=(
                                f"Near-miss gap of {dist:.4f} units between "
                                f"geometry {gid_i} ({pos_i}) and "
                                f"geometry {gid_j} ({pos_j})"
                            ),
                            details={
                                "distance": round(dist, 6),
                                "endpoint_a": {
                                    "geom_id": gid_i,
                                    "position": pos_i,
                                    "x": float(pt_i[0]),
                                    "y": float(pt_i[1]),
                                },
                                "endpoint_b": {
                                    "geom_id": gid_j,
                                    "position": pos_j,
                                    "x": float(pt_j[0]),
                                    "y": float(pt_j[1]),
                                },
                            },
                        )
                    )

        return findings
