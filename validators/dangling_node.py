"""
Dangling Node Detector

Detects endpoints that appear only once across the entire network (valence=1).
In a well-connected street network, most intersections have valence >= 2
(i.e., at least two lines meet). Isolated dangling nodes may indicate:
  - Missing connecting streets
  - Broken topology from generalization
  - Digitization errors

Note: Some dangling nodes are legitimate dead-ends (cul-de-sacs). The detector
flags them for manual review rather than treating them as definitive errors.
"""

import numpy as np
from collections import defaultdict
from typing import List, Tuple
from parsers.wkt_parser import Geometry
from validators.base_validator import BaseValidator, ValidationFinding
import config


def _round_point(pt: np.ndarray, decimals: int = 6) -> Tuple[float, float]:
    """Round a point to a hashable tuple for node matching."""
    return (round(float(pt[0]), decimals), round(float(pt[1]), decimals))


class DanglingNodeDetector(BaseValidator):
    """Detect dangling nodes (endpoints with valence < threshold)."""

    name = "dangling_node_detector"
    description = "Detects poorly connected endpoints in the network"

    def __init__(self, min_valence: int = None, snap_tolerance: float = None):
        self.min_valence = min_valence or config.MIN_ENDPOINT_VALENCE
        self.snap_tolerance = snap_tolerance or config.SNAP_TOLERANCE

    def validate(self, geometries: List[Geometry]) -> List[ValidationFinding]:
        # Build a node valence map
        # Key: rounded point tuple, Value: list of (geom_id, 'start'|'end')
        node_map = defaultdict(list)

        for geom in geometries:
            start_key = _round_point(geom.start_point)
            end_key = _round_point(geom.end_point)
            node_map[start_key].append((geom.id, "start"))
            node_map[end_key].append((geom.id, "end"))

        findings = []

        for node_pt, connections in node_map.items():
            valence = len(connections)
            if valence < self.min_valence:
                # Collect unique geometry IDs at this node
                geom_ids = list(set(gid for gid, _ in connections))
                findings.append(
                    ValidationFinding(
                        error_type="dangling_node",
                        severity=config.SEVERITY["dangling_node"],
                        geometry_ids=geom_ids,
                        location=node_pt,
                        description=(
                            f"Dangling node at ({node_pt[0]:.2f}, {node_pt[1]:.2f}) "
                            f"with valence {valence} (min required: {self.min_valence})"
                        ),
                        details={
                            "valence": valence,
                            "connections": [
                                {"geom_id": gid, "position": pos}
                                for gid, pos in connections
                            ],
                        },
                    )
                )

        return findings
